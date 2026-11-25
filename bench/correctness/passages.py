"""Fixed natural-language passages for teacher-forced scoring (no dataset download)."""

PASSAGES = [
    "The three most important ideas in distributed systems are replication, consensus and partitioning. "
    "Replication keeps copies of data on several machines so that the failure of one machine does not lose "
    "information. Consensus lets those machines agree on the order of updates even when messages are delayed.",
    "To bake a simple loaf of bread, mix flour, water, salt and a small amount of yeast, then knead the dough "
    "until it is smooth and elastic. Let it rise in a warm place for about an hour, shape it, let it rise again, "
    "and bake it in a hot oven until the crust is deep brown.",
    "In 1905 Albert Einstein published four papers that changed physics. One explained the photoelectric "
    "effect using quanta of light, another described Brownian motion, a third introduced special relativity, "
    "and the last showed that mass and energy are equivalent.",
    "def binary_search(items, target):\n    lo, hi = 0, len(items) - 1\n    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n        if items[mid] == target:\n            return mid\n"
    "        if items[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
]
