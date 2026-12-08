
import sys
import json
import argparse
import math
import numpy as np
import plotly.graph_objects as go


def buildKSample(x1, x2, k):
    K = np.empty((len(x1), len(x2)))
    K[:] = np.nan
    for i in range(len(x1)):
        for j in range(len(x2)):
            value = k(x1=x1[i], x2=x2[j])
            K[i, j] = value
    return K


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_GP_samples", type=int,
                        help=("number of function samples from the Gaussian "
                              "process to plot"), default=3)
    parser.add_argument("--x", type=str,
                        help="abscissa values for training data",
                        default="[-4.3, -3, -1.5, 0,  2]")
    parser.add_argument("--f", type=str,
                        help="ordinate values for training data",
                        default="[  -2,  0,    1, 2, -1]")
    parser.add_argument("--n_predictions", type=int,
                        help="number of predictions", default=100)
    parser.add_argument("--min_x_predictions", type=float,
                        help="minimum abscissa value for predictions",
                        default=-5.0)
    parser.add_argument("--max_x_predictions", type=float,
                        help="maximum abscissa value for predictions",
                        default=5.0)
    args = parser.parse_args()

    n_GP_samples = args.n_GP_samples
    x = [float(x_value) for x_value in json.loads(args.x)]
    f = [float(f_value) for f_value in json.loads(args.f)]
    n_predictions = args.n_predictions
    min_x_predictions = args.min_x_predictions
    max_x_predictions = args.max_x_predictions

    # calculate posterior mean and covariance
    mu = lambda x: 0
    kSquaredExponential = lambda x1, x2: math.exp(-0.5*((x1-x2)**2))

    posterior_samples = np.empty((n_predictions, n_GP_samples))

    x_star = np.linspace(start=min_x_predictions, stop=max_x_predictions, num=n_predictions)
    K_XX = buildKSample(x1=x, x2=x, k=kSquaredExponential)
    K_XstarX = buildKSample(x1=x_star, x2=x, k=kSquaredExponential)
    K_XstarXstar = buildKSample(x1=x_star, x2=x_star, k=kSquaredExponential)

    v = np.linalg.solve(a=K_XX, b=f)
    posterior_mean = np.dot(a=K_XstarX, b=v)
    u = np.linalg.solve(a=K_XX, b=K_XstarX.T)
    posterior_cov = K_XstarXstar - np.dot(a=K_XstarX, b=u)

    # sample from posterior
    for i in range(n_GP_samples):
        posterior_samples[:,i] = np.random.multivariate_normal(
            mean=posterior_mean, cov=posterior_cov)

    posterior_std = np.sqrt(np.diag(posterior_cov))
    ci95Pup = posterior_mean + 1.98 * posterior_std
    ci95Pdown = posterior_mean - 1.98 * posterior_std

    fig = go.Figure()

    # plot training samples
    trace = go.Scatter(x=x, y=f, mode="markers", marker_symbol="cross",
                       marker_size=10, marker_color="black", showlegend=False)
    fig.add_trace(trace)

    # plot posterior confidence band
    trace = go.Scatter(x=np.concatenate((x_star, x_star[::-1])),
                       y=np.concatenate((ci95Pdown, ci95Pup[::-1])),
                       fill="toself",
                       fillcolor="rgba(128, 128, 128, 0.3)",
                       line=dict(color="rgba(128, 128, 128, 0.0)"),
                       showlegend=False)
    fig.add_trace(trace)

    # plot posterior samples
    for i in range(n_GP_samples):
        trace = go.Scatter(x=x_star, y=posterior_samples[:, i], mode="lines",
                           name=f"posterior sample {i}")
        fig.add_trace(trace)

    fig.update_xaxes(title="input x")
    fig.update_yaxes(title="output f(x)")

    fig.show()

    breakpoint()


if __name__=="__main__":
    main(sys.argv)

