.. meta::
   :description: dlordinal is an open-source Python library for deep ordinal classification (ordinal regression) with PyTorch. It includes loss functions, output layers, soft labels, metrics and datasets.
   :keywords: ordinal classification, ordinal regression, deep learning, PyTorch, Python, loss functions, soft labels

dlordinal: deep ordinal classification in PyTorch
=================================================

**dlordinal** is an open-source Python library for deep ordinal classification, also
known as ordinal regression, built on PyTorch. It is designed for problems where the
classes have a natural order, such as disease severity, age groups or quality ratings,
and where confusing distant classes is worse than confusing adjacent ones.

Installation
------------

.. code-block:: bash

   pip install dlordinal

dlordinal requires Python 3.10 or later.

Quick start
-----------

The losses are standard PyTorch modules. This example trains a small network with
:class:`~dlordinal.losses.TriangularLoss`, which replaces the one-hot targets with soft
labels that give some probability to the adjacent classes, and evaluates it with two
ordinal metrics:

.. code-block:: python

   import torch
   from torch import nn

   from dlordinal.losses import TriangularLoss
   from dlordinal.metrics import accuracy_off1, amae

   torch.manual_seed(0)
   num_classes = 5

   # Synthetic data: the class increases with the sum of the features
   X = torch.randn(500, 10)
   y = torch.bucketize(X.sum(dim=1), torch.tensor([-4.0, -1.5, 1.5, 4.0]))

   model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, num_classes))
   loss_fn = TriangularLoss(base_loss=nn.CrossEntropyLoss(), num_classes=num_classes)
   optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

   for _ in range(200):
       optimizer.zero_grad()
       loss = loss_fn(model(X), y)
       loss.backward()
       optimizer.step()

   y_pred = model(X).argmax(dim=1)
   print("AMAE:", amae(y, y_pred))
   print("1-off accuracy:", accuracy_off1(y, y_pred))

What is included
----------------

- :ref:`Loss functions <losses>`: soft labelling losses (triangular, beta, binomial,
  Poisson, exponential, geometric), CORN, CDW-CE, EMD, SORD, SLACE and weighted kappa.
- :ref:`Output layers <output_layers>`: cumulative link model (CLM), stick-breaking,
  COPOC, binomial, Poisson and Gaussian uncertainty layers.
- :ref:`Metrics <metrics>`: AMAE, MMAE, ranked probability score, 1-off accuracy, GMSEC
  and minimum sensitivity, among others.
- :ref:`Soft labelling <soft_labelling>`: generators of soft labels for ordinal targets.
- :ref:`Dropout <dropout>`: hybrid dropout for ordinal problems.
- :ref:`Wrappers <wrappers>`: CORN and ordinal binary decomposition with ECOC.
- :ref:`Datasets <datasets>`: FGNet, Adience and HCI.

Tutorials
---------

- `Ordinal loss functions <https://github.com/ayrna/dlordinal/blob/main/tutorials/losses_tutorial.ipynb>`_
- `Using dlordinal with skorch and scikit-learn <https://github.com/ayrna/dlordinal/blob/main/tutorials/dlordinal_with_skorch_tutorial.ipynb>`_
- `Ordinal regression with CORN <https://github.com/ayrna/dlordinal/blob/main/tutorials/corn_skorch_tutorial.ipynb>`_
- `Ordinal binary decomposition with ECOC <https://github.com/ayrna/dlordinal/blob/main/tutorials/ecoc_tutorial.ipynb>`_
- `Stick-breaking output layer <https://github.com/ayrna/dlordinal/blob/main/tutorials/stick_breaking_tutorial.ipynb>`_
- `Unimodal output layer with COPOC <https://github.com/ayrna/dlordinal/blob/main/tutorials/copoc_tutorial.ipynb>`_
- `Hybrid dropout <https://github.com/ayrna/dlordinal/blob/main/tutorials/hybrid_dropout_tutorial.ipynb>`_
- Datasets: `FGNet <https://github.com/ayrna/dlordinal/blob/main/tutorials/fgnet_tutorial.ipynb>`_, `Adience <https://github.com/ayrna/dlordinal/blob/main/tutorials/adience_tutorial.ipynb>`_
  and `HCI <https://github.com/ayrna/dlordinal/blob/main/tutorials/hci_tutorial.ipynb>`_

Citation
--------

If you use dlordinal, please cite the
`paper published in Neurocomputing <https://doi.org/10.1016/j.neucom.2024.129305>`_:

.. code-block:: bibtex

   @article{berchez2025dlordinal,
     title={dlordinal: A Python package for deep ordinal classification},
     author={B{\'e}rchez-Moreno, Francisco and Ayll{\'o}n-Gavil{\'a}n, Rafael and Vargas, V{\'\i}ctor M and Guijo-Rubio, David and Herv{\'a}s-Mart{\'\i}nez, C{\'e}sar and Fern{\'a}ndez, Juan C and Guti{\'e}rrez, Pedro A},
     journal={Neurocomputing},
     pages={129305},
     year={2025},
     publisher={Elsevier},
     doi={10.1016/j.neucom.2024.129305}
   }

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   api

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
