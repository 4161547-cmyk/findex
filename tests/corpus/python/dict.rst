Dictionaries
============

A dict is a hash table. Keys must be hashable: hash(a) == hash(b) whenever a == b.
Dict lookup is O(1) on average. The event of a resize rebuilds the table.
