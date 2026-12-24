"""Entry point alias for the PLE harness.

This module simply imports and runs the main serve module. It exists because
the competition brief mentions 'serve.py / harness.py' as acceptable entry
points. The actual implementation lives in serve.py.
"""

from serve import solve

if __name__ == "__main__":
    import taskbridge

    taskbridge.run(solve)
