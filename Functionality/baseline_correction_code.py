"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script provides a collection of advanced baseline correction algorithms for spectral data processing, including Asymmetric Least Squares (AsLS), Adaptive Iteratively Reweighted Penalized Least Squares (airPLS), and Asymmetric Reweighted Penalized Least Squares (arPLS) to iteratively estimate and subtract background signals from chromatograms or spectra while preserving peak integrity.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import numpy as np
from scipy.sparse import diags, csc_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.sparse import diags, eye, csc_matrix, spdiags  
from scipy.linalg import cholesky
from scipy.linalg import norm
from numpy.linalg import inv
from numpy import diff, mean, std, exp
import matplotlib.pyplot as plt

def whittaker_smooth(x, w, lambda_, differences=1):
    '''
    Penalised least squares algorithm for background fitting

    input
        x: input data (i.e. chromatogram of spectrum)
        w: binary masks (value of the mask is zero if a point belongs
        to peaks and one otherwise)
        lambda_: parameter that can be adjusted by user. The larger
        lambda is,  the smoother the resulting background
        differences: integer indicating the order of the difference
        of penalties

    output
        the fitted background vector
    '''
    X = np.matrix(x)
    m = X.size
    i = np.arange(0, m)
    E = eye(m, format='csc')
    D = E[1:] - E[:-1]  # numpy.diff() does not work with sparse matrix. This is a workaround.
    W = diags(w, 0, shape=(m, m))
    A = csc_matrix(W + (lambda_ * D.T * D))
    B = csc_matrix(W * X.T)
    background = spsolve(A, B)
    return np.array(background)

def air_pls(x, lambda_=2, porder=10, itermax=25):
    '''
    Adaptive iteratively reweighted penalised least squares for
    baseline fitting

    input
        x: input data (i.e. chromatogram of spectrum)
        lambda_: parameter that can be adjusted by user.
        The larger lambda is,  the smoother the resulting background,
        z porder: adaptive iteratively reweighted penalised
        least squares for baseline fitting

    output
        the fitted background vector
    '''
    m = x.shape[0]
    w = np.ones(m)
    for i in range(1, itermax + 1):
        z = whittaker_smooth(x, w, lambda_, porder)
        d = x - z
        dssn = np.abs(d[d < 0].sum())
        if (dssn < 0.001 * (abs(x)).sum() or i == itermax):
            if (i == itermax):
                print('WARNING: Max iteration reached!')
            break
        w[d >= 0] = 0  # d>0 means that this point is part
        w[d < 0] = np.exp(i * np.abs(d[d < 0]) / dssn)
        w[0] = np.exp(i * (d[d < 0]).max() / dssn)
        w[-1] = w[0]
    return z



def AsLS(y, lambda_val, p):
    '''
    asLS algorithm (by Eilers, 2005)
    Parameters:
    y -- the raw spectrum
    lambda_val -- the smoothing parameter
    p -- the asymmetric weight
    Returns:
    corrected_spectrum -- the baseline-corrected spectrum
    '''
    m = len(y)
    D = np.diff(np.eye(m), 0)
    w = np.ones(m)
    prev_w = np.zeros(m)  # Initialise prev_w for comparison
    
    for it in range(1, 1000):  # Set a maximum limit of iterations 
        W = spdiags(w, 0, m, m)
        C = cholesky(W + lambda_val * (D.T @ D))
        z = np.linalg.solve(C, np.linalg.solve(C.T, w * y))
        diffSpec = y - z
        median_diff = np.median(diffSpec)
        mad = np.median(np.abs(diffSpec - median_diff))
        w = p * (diffSpec > 0) + (1 - p) * (diffSpec < 0)
        w[abs(diffSpec - median_diff) > 4 * mad] = 0
        
        # Check for convergence by comparing with previous w after the first iteration
        if it > 1 and np.array_equal(w, prev_w):
            print("Weights 'w' have converged in iteration", it)
            break  # Exit the loop if weights have converged
        
        prev_w = w.copy()  # Update prev_w for the next iteration
        
        # Visualization (optional for checking)
        plt.plot(z, label='baseline')
        plt.plot(y, label='y value')
        plt.legend()
        plt.show()
        
        correctedSpectrum = y - z
    
    else:
        print("Weights 'w' did not converge within 1000 iterations")
    
    return correctedSpectrum


def diff_sparse(n, k=1):
    diagonals = [np.ones(n - abs(k)) * (-1)**(k + 1) / k**2]
    print('not flat', diagonals)
    offsets = [k]
    print('offsets', offsets)
    diagonals = [item for sublist in diagonals for item in sublist]
    print('diagonals', diagonals)
    offsets = [item for sublist in offsets for item in sublist]
    print('offsets two:', offsets)
    z = csc_matrix((diagonals, offsets), shape=(n, n))
    print('z:', z)

    return z

def baseline_arPLS(y, ratio=1e-4, lam=1e5, niter=50):
    """
    Asymmetric Reweighted Penalized Least Squares baseline correction.
    
    Parameters:
    y (numpy.ndarray): The spectral data (intensity values)
    ratio (float): Baseline threshold for asymmetric weighting
    lam (float): Smoothness parameter
    niter (int): Number of iterations
    
    Returns:
    numpy.ndarray: The estimated baseline
    """
    L = len(y)
    
    # Create difference matrix using sparse matrices
    diag = np.ones(L-2)
    D = csc_matrix((L, L-2))
    
    # Fill the difference matrix
    for i in range(L-2):
        D[i, i] = 1
        D[i+1, i] = -2
        D[i+2, i] = 1
    
    # Create H matrix
    H = lam * (D.dot(D.transpose()))
    
    # Initialize weights
    w = np.ones(L)
    W = csc_matrix((w, (range(L), range(L))), shape=(L, L))
    
    # Iterative process
    crit = 1
    count = 0
    
    while crit > ratio and count < niter:
        # Solve the system
        W_H = W + H
        z = spsolve(W_H, W.dot(y))
        
        # Calculate differences
        d = y - z
        dn = d[d < 0]
        
        if len(dn) > 0:
            m = np.mean(dn)
            s = np.std(dn)
            
            # Update weights
            w_new = 1 / (1 + np.exp(2 * (d - (2*s - m))/s))
            
            # Check convergence
            crit = np.linalg.norm(w_new - w) / np.linalg.norm(w)
            
            # Update weights
            w = w_new
            W = csc_matrix((w, (range(L), range(L))), shape=(L, L))
        else:
            # No negative elements, exit the loop
            break
        
        count += 1
    
    return z

def mcaLS(x, lambd1, lambd2, p, E, filter_x):
    N = len(x)
    E = (eye(N).tocsc(), 2)
    D = diff(eye(N).tocsc(), 2)
    H = lambd1 * D.T.dot(D)
    w = np.ones(N)
    S = lambd2 * E.T.dot(E)
    i = 0
    while True:
        W = diags(w, 0, N, N)
        C = cholesky(W + H + S)
        z = inv(C @ (C.T @ (w * x + S @ filter_x)))
        d = x - z
        dn = d[d < 0]
        m = mean(dn)
        s = std(dn)
        wt = 1 / (1 + exp(2 * (d - (2 * s - m)) / s))
        if norm(w - wt) / norm(w) < p or i == 180:
            break
        w = wt
        i += 1
