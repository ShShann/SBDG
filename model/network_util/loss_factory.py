import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from setutil.set_param import *
loss_factory_dict = {'mkmmd':'MKMMD_loss', 'cmkmmd':'CMKMMD_loss', 'spa':'SPA'}

