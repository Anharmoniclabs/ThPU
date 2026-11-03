def pytest_addoption(parser):
    group = parser.getgroup("ThPU seed validation")
    group.addoption("--thpu-seeds", type=int, default=2048,
                    help="Number of distinct seeds in the CPU torus regression")
    group.addoption("--thpu-start-seed", type=int, default=0,
                    help="First integer seed in the CPU torus regression")
    group.addoption("--thpu-report", help="Optional path to per-seed results from the journal CPU solver")
    group.addoption("--thpu-stabilized-report", help="Optional path to per-seed results from the stabilized CPU solver")
