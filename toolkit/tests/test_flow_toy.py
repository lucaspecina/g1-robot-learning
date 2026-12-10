import torch

from toolkit.flow import toy


def test_demos_respect_the_exact_proportion():
    demos = toy.sample_demos(400, left_fraction=0.7)
    assert demos.shape == (400, 2)
    assert int((demos[:, 0] < toy.TREE_CENTER[0]).sum()) == 280


def test_nobody_goes_through_the_tree():
    demos = toy.sample_demos(2000)
    distance = torch.linalg.vector_norm(demos - torch.tensor(toy.TREE_CENTER), dim=1)
    assert bool((distance > toy.TREE_RADIUS).all())


def test_moving_tree_respects_the_proportion_and_nobody_hits_it():
    tree, side, demo = toy.sample_moving_tree(1000, left_fraction=0.7)
    assert tree.shape == side.shape == demo.shape == (1000, 1)
    assert int((side < 0).sum()) == 700
    assert not bool(toy.in_tree(tree, demo).any())
    # La demo pasa del lado que dice `side`.
    assert bool(((demo - tree) * side > 0).all())
