"""A target is a fixed number of deleted groups. Never correct candidate structures."""

import sys

DEFAULT = {"A": 595, "B": 624, "C": 559, "S": 484}
RATES = {"A": 0.5551, "B": 0.5821, "C": 0.5215, "S": 0.4515}


def parse():
    if not sys.argv[1:]:
        return DEFAULT
    jobs = {}
    for arg in sys.argv[1:]:
        name, value = arg.split("=")
        assert name in DEFAULT and name not in jobs and 400 <= int(value) <= 700
        jobs[name] = int(value)
    return jobs
