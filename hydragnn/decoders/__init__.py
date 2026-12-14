###########################################################################################
# Sequential decoders attached to a HydraGNN backbone.
#
# Two decoders, exported directly rather than through a registry: the sequential Schur decoder and
# the PhiSNet block-wise matrix head
###########################################################################################

from hydragnn.decoders.schur import SchurDecoderModel
from hydragnn.decoders.phisnet import PhiSNetMatrixModel
# the DeepDFT probe decoder, which predicts the electron density at points rather than a matrix
from hydragnn.decoders.deepdft import DeepDFTDensityModel
