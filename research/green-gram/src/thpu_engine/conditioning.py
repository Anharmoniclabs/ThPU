"""Reproduce the isolated-vertex, positive-shift experiment on the journal CPU solver."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from . import journal as j
from .core_solver import implicit_green_solver


def isolated_problem(shift):
    """Two components on a 6x6 torus, one consisting only of vertex 0."""
    p = j.make_problem(6, 0, 123, 2, shift)
    a, b = j.torus_edges(6)
    cut = (a == 0) | (b == 0)
    p["changes"] = np.column_stack((a[cut], b[cut], np.full(cut.sum(), -1)))
    p["k"] = len(p["changes"])
    return p


def edge_product(laplacian, shift, x):
    """Compute the shifted product via weighted edge differences to limit cancellation."""
    entries = laplacian.tocoo()
    take = entries.row < entries.col
    a, b = entries.row[take], entries.col[take]
    flux = -entries.data[take, None] * (x[a] - x[b])
    y = shift * x
    np.add.at(y, a, flux)
    np.add.at(y, b, -flux)
    return y


def manufactured_cases(shift, laplacian):
    constants = np.full((36, 2), 1.0 + 2j)
    constants[0, 0] = 3j
    constants[:, 1] = 1.0
    constants[0, 1] = -35.0
    yield "component_constants", constants, constants / shift
    fluctuation = np.zeros_like(constants)
    fluctuation[10] = [.375 + .2j, -.7j]
    fluctuation[11] = -fluctuation[10]
    fluctuation[19] = [.125 - .7j, .3 - .1j]
    fluctuation[20] = -fluctuation[19]
    yield ("constants_plus_fluctuations",
           constants + edge_product(laplacian, shift, fluctuation),
           constants / shift + fluctuation)


def conditioning_rows():
    for shift in (.5, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10):
        problem = isolated_problem(shift)
        matrix = j.sparse_matrix(problem)
        laplacian = j.sparse_matrix(dict(problem, shift=0.0))
        condition = np.linalg.cond(matrix.toarray())
        solvers = {
            "journal_green_gram": j.cpu_green_factory(problem),
            "stabilized_green_gram": implicit_green_solver(problem),
            "sparse_lu": splu(matrix).solve,
        }
        for case, rhs, exact in manufactured_cases(shift, laplacian):
            for name, solve in solvers.items():
                result = solve(rhs)
                error = j.relative_error(result, exact)
                residual = j.relative_error(matrix @ result, rhs)
                edge_residual = j.relative_error(edge_product(laplacian, shift, result), rhs)
                yield dict(side=6, vertices=36, defects=4, rhs=2, shift=shift,
                           case=case, solver=name, matrix_condition_2=condition,
                           relative_error=error, relative_residual=residual,
                           edge_difference_residual=edge_residual,
                           passes_journal_gate=error < 1e-10 and residual < 1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_csv", type=Path)
    path = parser.parse_args().output_csv
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(conditioning_rows())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} conditioning measurements to {path}")


if __name__ == "__main__":
    main()
