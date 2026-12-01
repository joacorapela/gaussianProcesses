
import sys
import pdb
import math
import numpy as np
import matplotlib.pyplot as plt

def buildKSample(x, k):
    K = np.empty((len(x), len(x)))
    np.fill_diagonal(K, 1)
    for i in range(len(x)):
        for j in range(i, len(x)):
            value = k(x1=x[i], x2=x[j])
            K[i,j]=value
            K[j,i]=value
    return K

def buildMuSample(x, mu):
    muSample = np.empty(len(x))
    for i in range(len(x)):
        muSample[i] = mu(x=x[i])
    return muSample

def getCi95P(x, mu, k):
    ci95P = np.empty(2, len(x))
    muSample = buildMu(x=x)
    for i in range(len(x)):
        ci95P[:,i] = mu(x[i])+2*math.sqrt(k(x[i], x[i]))*[-1,1]
    return ci95P

def main(argv):
    nSamples = 3
    minX = -5
    maxX = 5
    xlab= "X"
    ylab = "Y"
    marker = "x"
    ci95PAlpha = .5
    ci95PColor = "gray"
    mu = lambda x: 0
    kSquaredExponential = lambda x1, x2: math.exp(-0.5*((x1-x2)**2))

    if len(argv)!=2:
        raise ValueError("%s requires one argument: <number of points per GP sample>"%(argv[0]))

    N = int(argv[1])
    Y = np.empty((N, nSamples))
    x = np.sort(np.random.uniform(low=minX, high=maxX, size=N))
    muSample = buildMuSample(x=x, mu=mu)
    kSample = buildKSample(x=x, k=kSquaredExponential)
    for i in range(nSamples):
        Y[:,i] = np.random.multivariate_normal(mean=muSample, cov=kSample)
    ci95P = np.outer(a=(-1,1), b=muSample+2*np.diag(kSample))
    for j in range(Y.shape[1]):
        plt.plot(x, Y[:,j], marker=marker)
    plt.fill_between(x, ci95P[0,:], ci95P[1,:], alpha=ci95PAlpha, color=ci95PColor)
    plt.xlabel(xlab)
    plt.ylabel(ylab)

    plt.show()

    pdb.set_trace()

if __name__=="__main__":
    main(sys.argv)

