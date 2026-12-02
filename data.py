import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

S = 10.0  # scale factor

def build_past(raw):
    """
    takes raw positions (k,2) and orders from oldest to newest. Pads missing points
    and adds current position (0,0) to the end.
    Returns past data and a mask indicating real points (1) versus padded (0).
    """
    raw = raw[::-1]
    k = len(raw)
    past = np.zeros((5, 2), dtype=np.float32)
    mask = np.zeros(5, dtype=np.float32)
    if k:
        past[4-k:4] = raw
    mask[4-k:5] = 1
    return past, mask

def make_example(token, nusc, helper):
    """
    Turns one prediction token into one training example. Gets the vehicles past 2s and future
    6s in its own frame. Returns a dict containing: past (5, 2), mask (5,), future (12, 2),
    all in metres and float32, plus scene, category, instance and sample for tracing back.
    """
    instance, sample = token.split("_")
    raw_past = helper.get_past_for_agent(instance, sample, seconds=2, in_agent_frame=True)
    past, mask = build_past(raw_past)
    future = helper.get_future_for_agent(instance, sample, seconds=6, in_agent_frame=True)
    future = np.asarray(future, dtype=np.float32)
    scene = nusc.get('scene', nusc.get('sample', sample)['scene_token'])['name']
    category = helper.get_sample_annotation(instance, sample)['category_name']
    return {"past": past,
            "mask": mask,
            "future": future,
            "scene": scene,
            "category": category,
            "instance": instance,
            "sample": sample
            }


VAL_SCENES = {"scene-0757", "scene-0061"}

def build_splits(nusc, helper, mini_train, mini_val):
    """
    Builds train, val and tests sets, each split  by scene, no scene can appear in two splits.
    mini_train examples from VAL_SCENES are put in val and the rest are put in train; all mini_val
    examples are put in test set. Returns train, val and test sets.
    """
    train, val, test = [], [], []
    for i in mini_train:
        example = make_example(i, nusc, helper)
        if example["scene"] in VAL_SCENES:
            val.append(example)
        else:
            train.append(example)
    for j in mini_val:
        example = make_example(j, nusc, helper)
        test.append(example)
    return train, val, test



class TrajectoryDataset(Dataset):
    """
    Pytorch dataset over a list of example dicts.
    Each item returns past (5,2), mask (5,) and
    future (12,2) as float32 tensors, normalized
    by S= 10 metres, plus scene and category. Multiply
    model outputs  by S to get back to metres.
    """
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ex = self.examples[i]
        return {
            "past":   torch.from_numpy(ex["past"] / S),
            "mask":   torch.from_numpy(ex["mask"]),
            "future": torch.from_numpy(ex["future"] / S),
            "scene": ex["scene"], "category": ex["category"],
        }
