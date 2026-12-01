
import sys
import pdb
import math
import numpy as np
import matplotlib.pyplot as plt

def buildKSample(x1, x2, k):
    K = np.empty((len(x1), len(x2)))
    K[:] = np.nan
    for i in range(len(x1)):
        for j in range(len(x2)):
            value = k(x1=x1[i], x2=x2[j])
            K[i,j]=value
    return K

def getCi95P(x, mu, k):
    ci95P = np.empty(2, len(x))
    muSample = buildMu(x=x)
    for i in range(len(x)):
        ci95P[:,i] = mu(x[i])+2*math.sqrt(k(x[i], x[i]))*[-1,1]
    return ci95P

def main(argv):
    nSamples = 3
    x = np.array([-4.3, -3, -1.5, 0,  2])
    f = np.array([  -2,  0,    1, 2, -1])
    minX = -5
    maxX = 5
    xlab= "x"
    ylab = "f"
    marker = "x"
    ci95PAlpha = .5
    ci95PColor = "gray"
    mu = lambda x: 0
    kSquaredExponential = lambda x1, x2: math.exp(-0.5*((x1-x2)**2))

    if len(argv)!=2:
        raise ValueError("%s requires one argument: <number of points per GP sample>"%(argv[0]))

    N = int(argv[1])
    fStar = np.empty((N, nSamples))
    xStar = np.sort(np.random.uniform(low=minX, high=maxX, size=N))
    kXX = buildKSample(x1=x, x2=x, k=kSquaredExponential)
    kXStarX = buildKSample(x1=xStar, x2=x, k=kSquaredExponential)
    kXStarXStar = buildKSample(x1=xStar, x2=xStar, k=kSquaredExponential)
    v = np.linalg.solve(a=kXX, b=f)
    muSample = np.dot(a=kXStarX, b=v)
    # plt.plot(xStar, muSample, marker="o"); plt.show()
    # pdb.set_trace()
    u = np.linalg.solve(a=kXX, b=kXStarX.T)
    kSample = kXStarXStar-np.dot(a=kXStarX, b=u)
    for i in range(nSamples):
        fStar[:,i] = np.random.multivariate_normal(mean=muSample, cov=kSample)
    stdSample = np.sqrt(np.diag(kSample))
    ci95Pup = muSample+2*stdSample
    ci95Pdown = muSample-2*stdSample

    for j in range(fStar.shape[1]):
        plt.plot(xStar, fStar[:,j], marker=marker)
    plt.fill_between(xStar, ci95Pdown, ci95Pup, alpha=ci95PAlpha, color=ci95PColor)
    plt.xlabel(xlab)
    plt.ylabel(ylab)

    plt.show()

    pdb.set_trace()

if __name__=="__main__":
    main(sys.argv)

