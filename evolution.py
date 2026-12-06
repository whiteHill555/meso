"""MESO entry point."""

from meso_evoluter import MESOEvoluter


def meso_evo(args, evaluator):
    optimizer = MESOEvoluter(args, evaluator)
    return optimizer.evolute()
