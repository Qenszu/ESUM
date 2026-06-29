# ESUM — Elements of Statistical Machine Learning

Laboratory solutions for the **Elements of Statistical Machine Learning** (ESUM) course at [AGH University of Krakow](https://www.agh.edu.pl/). The labs explore probabilistic modeling, Bayesian inference, and machine learning using Python, NumPy, SciPy, and TensorFlow Probability.

## Labs overview

| Lab   | Topic                                              | Key concepts                                                                                       |
| ----- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| **1** | [Monte Carlo introduction](lab1/lab1.ipynb)        | Estimating π, high-dimensional volume ratios, uniform sampling on a ball, von Neumann debiasing    |
| **2** | [Noisy radar echoes](lab2/lab2_done.ipynb)         | Multivariate Gaussian priors/posteriors, conjugate Bayesian updates, iterative vs. batch inference |
| **3** | [Linear regression](lab3/lab3.ipynb)               | OLS, Bayesian linear regression, MAP fit, posterior uncertainty, posterior predictive              |
| **4** | [Gaussian Process Regression](lab4/lab4.ipynb)     | Covariance kernels, GP sampling, GP regression, Bayesian Optimization                              |
| **5** | [Multinomial logistic regression](lab5/lab5.ipynb) | Softmax, cross-entropy, gradient descent, MNIST classification, L1 regularization                  |
| **6** | [TensorFlow Probability](lab6/lab6.ipynb)          | Bayesian linear regression in TF, posterior sampling, importance sampling, Hogg et al. dataset     |

### Lab 1 — Monte Carlo introduction to Python, NumPy and Jupyter

- Estimate π by Monte Carlo integration over a unit disc
- Estimate the volume ratio of a _d_-dimensional ball vs. inscribing hypercube
- Explore pitfalls of naive uniform sampling inside a high-dimensional ball
- Debiasing an unfair coin using only biased coin flips (`make_coin_fair`)

### Lab 2 — Estimating object location from noisy radar echoes

- Model radar measurements as multivariate Gaussian noise
- Derive and implement conjugate Bayesian updates (`estimate_location_from_echo`)
- Iteratively fuse multiple independent echoes (`estimate_location_from_echo_n`)
- Compare iterative updates with a single-pass batch solution (`estimate_location_from_echo_batch`)
- Visualize prior/posterior uncertainty with MVN iso-density contours

### Lab 3 — Linear regression

- Work with the [Hogg et al. (2010)](https://arxiv.org/abs/1008.4686) regression dataset (`hogg_data`)
- Fit a model with ordinary least squares (`OLS`)
- Implement conjugate Bayesian linear regression (`bayes_lin_reg`) with Gaussian prior on weights
- Visualize posterior over regression parameters (`plot_posteriors`, `plot_posterior_samples`)
- Compute posterior predictive distributions for new inputs (`posterior_predictive`)
- Compare MAP/OLS point estimates with full Bayesian uncertainty quantification

### Lab 4 — Gaussian Process Regression and its Applications

- Define and compare covariance functions: white noise, Gaussian (RBF), periodic, and Matérn kernels
- Sample functions from Gaussian processes (`sample_gp`) and visualize random draws (`plot_gp_samples`)
- Perform Gaussian Process Regression on noisy observations (`gp_regression`, `plot_gpr`)
- Apply GP regression to **Bayesian Optimization** of a black-box function
- Implement acquisition functions — probability of improvement (`probability_of_improvement`) and expected improvement (`opt_acquisition`)
- Run the optimization loop (`bayes_opt`) on a challenging test function (`hard_f`)

### Lab 5 — Multinomial logistic regression

- Load and preprocess the [MNIST](http://yann.lecun.com/exdb/mnist/) handwritten digits dataset
- Implement `softmax`, cross-entropy (`xentropy`), its gradient (`grad_xentropy`), and `classify`
- Train with gradient descent (`gd_fit`) — reaches ~85% validation accuracy after 100 steps
- Extend with L1-regularized training (`gd_fit_reg`)

### Lab 6 — Introduction to TensorFlow and TensorFlow Probability

- Bayesian linear regression on the Hogg et al. dataset (revisited from Lab 3, now in TensorFlow)
- Analytic posterior (`bayes_lin_reg`) and posterior sampling with `tfd.MultivariateNormalFullCovariance`
- Importance sampling for a model with unknown observation noise (`IS_weights`, `IS_mean_std`, `log_likelihood`)
- Visualize posterior predictive lines and uncertainty bands

## Requirements

Core dependencies used across the notebooks:

| Package                | Used in         |
| ---------------------- | --------------- |
| Python 3.x             | All labs        |
| NumPy                  | All labs        |
| Matplotlib             | All labs        |
| SciPy                  | Labs 2, 3, 4, 6 |
| Jupyter / IPython      | All labs        |
| `mnist`                | Lab 5           |
| TensorFlow             | Lab 6           |
| TensorFlow Probability | Lab 6           |

Optional: `mkl` (Intel MKL thread control, referenced in Lab 1).

### Setup

```bash
# Clone the repository
git clone https://github.com/Qenszu/ESUM.git
cd ESUM

# Create and activate a virtual environment (example with conda)
conda create -n esum python=3.11 numpy matplotlib scipy jupyter ipython -y
conda activate esum

# Lab 5
pip install mnist

# Lab 6
pip install tensorflow tensorflow-probability

# Launch Jupyter
jupyter notebook
```

Open the desired notebook (e.g. `lab4/lab4.ipynb`) and run all cells.

## How to use

1. Navigate to the lab folder for the assignment you want to work on.
2. Open the `.ipynb` file in Jupyter Lab, Jupyter Notebook, or VS Code.
3. Run cells top to bottom — each notebook is self-contained with data loading, helper functions, exercises, and plots.

## Course context

ESUM is an obligatory laboratory course in the AGH Computer Science programme. It covers statistical and probabilistic foundations of machine learning, including Monte Carlo methods, regression, Gaussian processes, classification, Bayesian inference, and MCMC. Material is presented in English.

## License

This repository contains coursework solutions. Use it for learning and reference; if you reuse or adapt code, please credit the original authors appropriately.
