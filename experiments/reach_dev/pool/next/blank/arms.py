"""unified/arms.py, unchanged, with one thing that its plan did not need: an open request to a Base model. A short answer of a Base model ends at a line break; a long one has several lines, and the drafts of
every other method on Infinity-Chat keep them (src/data_utils.py, strip_generation_text). So the tree, too, ends an answer to an open request at the stop tokens of the model only."""
from unittest.mock import patch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next.unified import arms as unified
setup, reader = unified.setup, unified.before.reader


def lines(kit, item):
    net = reader(kit, item)
    if item['dataset'] == 'infinity_chat100': net.stops = opening.STOPS
    return net


def generate(kit, q, seed, arm, seeds):
    with patch.object(unified.before, 'reader', lines): return unified.generate(kit, q, seed, arm, seeds)
