import sys
import argparse
import math
import numpy as np
import plotly.graph_objects as go


def buildKSample(x, k):
    K = np.empty((len(x), len(x)))
    np.fill_diagonal(K, 1)
    for i in range(len(x)):
        for j in range(i, len(x)):
            value = k(x1=x[i], x2=x[j])
            K[i, j] = value
            K[j, i] = value
    return K


def buildMuSample(x, mu):
    muSample = np.empty(len(x))
    for i in range(len(x)):
        muSample[i] = mu(x=x[i])
    return muSample


def getCi95P(x, mu, k):
    ci95P = np.empty(2, len(x))
    for i in range(len(x)):
        ci95P[:, i] = mu(x[i]) + 2 * math.sqrt(k(x[i], x[i]))*[-1, 1]
    return ci95P


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_GP_samples", type=int,
                        help="number of GP samples", default=3)
    parser.add_argument("--min_x", type=float,
                        help="minimum value for the x axis", default=-5.0)
    parser.add_argument("--max_x", type=float,
                        help="maximum value for the x axis", default=5.0)
    parser.add_argument("--n_x_points", type=int,
                        help="number of x points", default=100)
    args = parser.parse_args()

    n_GP_samples = args.n_GP_samples
    min_x = args.min_x
    max_x = args.max_x
    n_x_points = args.n_x_points

    def mu(x):
        return 0

    def kSquaredExponential(x1, x2):
        return math.exp(-0.5*((x1-x2)**2))

    Y = np.empty((n_x_points, n_GP_samples))
    x = np.linspace(min_x, max_x, n_x_points)
    muSample = buildMuSample(x=x, mu=mu)
    kSample = buildKSample(x=x, k=kSquaredExponential)
    for i in range(n_GP_samples):
        Y[:, i] = np.random.multivariate_normal(mean=muSample, cov=kSample)
    ci95P_lower = muSample - 1.96 * np.diag(kSample)
    ci95P_upper = muSample + 1.96 * np.diag(kSample)

    fig = go.Figure()
    for j in range(Y.shape[1]):
        trace = go.Scatter(x=x, y=Y[:, j],
                           mode="lines+markers",
                           name=f"sample {j}")
        fig.add_trace(trace)
    trace = go.Scatter(x=np.concatenate((x, x[::-1])),
                       y=np.concatenate((ci95P_lower, ci95P_upper[::-1])),
                       fill="toself",
                       fillcolor="rgba(128, 128, 128, 0.3)",
                       line=dict(color="rgba(128, 128, 128, 0.0)"),
                       showlegend=False)
    fig.add_trace(trace)
    fig.update_xaxes(title="x")
    fig.update_yaxes(title="y")

    fig.show()

    breakpoint()


if __name__ == "__main__":
    main(sys.argv)
