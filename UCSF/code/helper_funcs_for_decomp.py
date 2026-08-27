#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 'now'

import pickle

# import os
# import sys
# import numpy as np
# import pandas as pd
# from datetime import datetime

# DATE = datetime.now().strftime('%Y-%m-%d')


# %%
def read_pickle(file):
    obj = pickle.load(open(file, 'rb'))

    return obj

