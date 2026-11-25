"""
The benchmark: simulate runs, score filters on them (v1.3.0).

    from emendo.bench import simulate, evaluate, load_run, Cold, Warm

    run = simulate("scenario.json", "profile.json", seed = 0)    # §9 steps 1–8
    run.save("run.zip")                                          # §13.2

    result = evaluate({"mahony_a": Mahony(k_p = 1.0, k_i = 0.3),
                       "mahony_b": Mahony(k_p = 2.0, k_i = 0.1)},
                      load_run("run.zip"), start = Warm(offset = ([0, 0, 1], 5.0)))
    result.save("report")      # report.json and report.series.zip
    result.series["mahony_a"]  # per-sample errors

§9'S ASSEMBLY HELPER. bench only composes: generation, devices, alignment,
the harness and the metrics all live where they did. It may import every
member of the library except the two frontends (cli, studio), and nothing
imports it — `emendo.Run` and its siblings reach it lazily, by name.
"""

# API
from ._evaluate import evaluate
from ._result import Result
from ._run import Run, load_run, simulate, truth
from ._starts import Cold, Warm

# Export
__all__ = [
    # Classes
    'Run',
    'Result',
    'Cold',
    'Warm',

    # Functions
    'truth',
    'simulate',
    'load_run',
    'evaluate',
]