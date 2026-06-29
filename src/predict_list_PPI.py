import os, sys, time, torch, string, zipfile, argparse
import numpy as np
from data_loader import MSAFeaturize
from RoseTTAFoldModel import RF2trackModule
from kinematics import xyz_to_t2d
from chemical import INIT_CRDS
from AuxiliaryPredictor import DistanceNetwork


N_cycle = 3


def load_checkpoint(chk_fn, map_location):
    try:
        return torch.load(chk_fn, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(chk_fn, map_location=map_location)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-list_fn",
        required=True,
        help="List file containing input pMSA, L1 (length of the first protein)",
    )
    parser.add_argument("-model_file", required=True, help="The trained model to use")
    parser.add_argument(
        "-number_seqs",
        type=int,
        default=5000,
        help="Number of paired sequences to include for inference. Default is 5000",
    )
    parser.add_argument(
        "-device",
        default=None,
        help="Torch device to run on (e.g. 'cuda:0', 'cpu'). "
        "If omitted, auto-selects the GPU with the most free memory.",
    )
    args = parser.parse_args()
    return args


def pick_device():
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    if n == 0:
        return "cpu"
    if n == 1:
        return "cuda:0"
    best_i, best_free = 0, -1
    for i in range(n):
        try:
            free_bytes, _ = torch.cuda.mem_get_info(i)
        except Exception:
            free_bytes = -1
        if free_bytes > best_free:
            best_i, best_free = i, free_bytes
    return f"cuda:{best_i}"


def prep_input(msa, L1, L2, device):
    msa_in = torch.tensor(msa)
    msa_orig = msa_in[None].long().to(device)  # (B, N, L)
    idx = torch.arange(L1 + L2)
    idx[L1:] += 200
    idx = idx[None].to(device)

    chain_idx = torch.zeros((L1 + L2, L1 + L2)).long()
    chain_idx[:L1, :L1] = 1
    chain_idx[L1:, L1:] = 1
    chain_idx = chain_idx[None].to(device)

    qlen = L1 + L2
    xyz_t = (
        INIT_CRDS.reshape(1, 1, 27, 3).repeat(1, qlen, 1, 1)[None].to(device)
    )  # (B, T, L, 27, 3)
    t1d = torch.nn.functional.one_hot(
        torch.full((1, qlen), 20, device=device).long(), num_classes=21
    ).float()  # all gaps
    conf = torch.zeros((1, qlen, 1), device=device).float()
    t1d = torch.cat((t1d, conf), -1)[None]  # (B, T, L, D)
    mask_t = torch.full((1, qlen, 27), False, device=device)[None]  # (B, T, L, 27)

    mask_t_2d = mask_t[:, :, :, :3].all(dim=-1)  # (B, T, L)
    mask_t_2d = mask_t_2d[:, :, None] * mask_t_2d[:, :, :, None]  # (B, T, L, L)
    mask_t_2d = (
        mask_t_2d.float() * chain_idx.float()[:, None]
    )  # (ignore inter-chain region because we don't use any complex templates)
    t2d = xyz_to_t2d(xyz_t, mask_t_2d)  # 2D features for templates (B, T, L, L, 37+6+1)

    network_input = {}
    network_input["msa_orig"] = msa_orig
    network_input["idx"] = idx
    network_input["t1d"] = t1d
    network_input["t2d"] = t2d
    network_input["same_chain"] = chain_idx
    return network_input


def _get_model_input(network_input, output_i, return_raw=False, use_checkpoint=False):
    """
    Get network inputs for the current recycling step
    It will return dictionary of network inputs & labels for MLM tasks (mask_msa & msa_seed_gt)
    """
    input_i = {}
    for key in network_input:
        if key == "msa_orig":
            seq, msa_seed, msa_extra, mask_msa, msa_seed_gt = MSAFeaturize(
                network_input["msa_orig"], {"MAXLAT": 128, "MAXSEQ": 1024}, p_mask=-1.0
            )
            input_i["seq"] = seq  # masked query sequence
            input_i["msa_seed"] = msa_seed  # masked seed MSA
            input_i["msa_extra"] = msa_extra  # extra MSA
        else:
            input_i[key] = network_input[key]
    msa_prev, pair_prev = output_i
    input_i["msa_prev"] = msa_prev
    input_i["pair_prev"] = pair_prev
    input_i["return_raw"] = return_raw
    input_i["use_checkpoint"] = use_checkpoint
    return input_i


args = get_args()
num_seqs = args.number_seqs
chk_fn = args.model_file
input_fn = args.list_fn
device = args.device or pick_device()
print(f"Using device: {device}")
try:
    model = RF2trackModule().to(device)
except Exception as e:
    print(f"Failed to initialize model on {device}: {e}", file=sys.stderr)
    sys.exit(1)

map_location = {f"cuda:{i}": device for i in range(torch.cuda.device_count())}
if device.startswith("cuda") and not map_location:
    map_location = {"cuda:0": device}
try:
    checkpoint = load_checkpoint(chk_fn, map_location)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
except Exception as e:
    print(f"Failed to load checkpoint {chk_fn}: {e}", file=sys.stderr)
    sys.exit(1)

results = {}
model.eval()
table = str.maketrans(dict.fromkeys(string.ascii_lowercase))
with open(input_fn, "r") as fp, open(input_fn + ".log", "w") as lp:
    lp.write("Input_MSA\tInteraction_probability\tCompute_time\n")
    for line_number, line in enumerate(fp, start=1):
        words = line.split()
        if not words:
            continue
        if len(words) != 2:
            lp.write(f"line {line_number} error! It does not have two columns\n")
            continue
        pair = words[0]

        try:
            msa = []
            seq_line = []
            with open(pair) as f_ent:
                for raw_line in f_ent:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    if raw_line[0] == ">":
                        if seq_line:
                            msa.append("".join(seq_line).translate(table))
                            seq_line = []
                            if len(msa) >= num_seqs:
                                break
                        continue
                    seq_line.append(raw_line)
                if seq_line and len(msa) < num_seqs:
                    msa.append("".join(seq_line).translate(table))

            if not msa:
                raise ValueError("MSA file contains no sequences")

            t_length = len(msa[0])
            L1 = int(words[1])
            L2 = t_length - int(words[1])
            msa = np.array([list(s) for s in msa], dtype="|S1").view(np.uint8)
            alphabet = np.array(list("ARNDCQEGHILKMFPSTWYVX-"), dtype="|S1").view(
                np.uint8
            )
            for i in range(alphabet.shape[0]):
                msa[msa == alphabet[i]] = i
            msa[msa > 21] = 21

            startT = time.time()
            network_input = prep_input(msa, L1, L2, device)
            with torch.no_grad():
                output_i = (None, None)
                for i_cycle in range(N_cycle):
                    if i_cycle < N_cycle - 1:
                        return_raw = True
                    else:
                        return_raw = False
                    input_i = _get_model_input(
                        network_input,
                        output_i,
                        return_raw=return_raw,
                        use_checkpoint=True,
                    )
                    output_i = model(**input_i)
                    if i_cycle < N_cycle - 1:
                        continue

                    logit_dist = output_i[0][0]
                    prob_dist = torch.nn.Softmax(dim=1)(logit_dist)
                    p_bind = prob_dist[:, :20].sum(dim=1)  # (B, L, L)
                    p_bind = p_bind * (
                        1.0 - network_input["same_chain"].float()
                    )  # (B, L, L)
                    p_bind = torch.nn.MaxPool2d(p_bind.shape[1:])(p_bind).view(-1)
                    p_bind = torch.clamp(p_bind, min=0.0, max=1.0)
                    _, N_seq, N_res = network_input["msa_orig"].shape
                    prob = np.sum(
                        prob_dist[0]
                        .permute(1, 2, 0)
                        .detach()
                        .cpu()
                        .numpy()[:L1, L1:, :20],
                        axis=-1,
                    ).astype(np.float16)

                    results[pair] = prob
                    endT = time.time()
                    lp.write(
                        pair
                        + "\t"
                        + str(round(p_bind.item(), 6))
                        + "\t"
                        + str(round(endT - startT, 6))
                        + "\n"
                    )
                    lp.flush()
                    np.savez_compressed(input_fn + ".npz", **results)
        except Exception as e:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            lp.write(pair + "\tFAILED\t" + str(e) + "\n")
            print(f"line {line_number} FAILED: {pair} - {e}", file=sys.stderr)
            continue
np.savez_compressed(input_fn + ".npz", **results)
print(input_fn, "done")
