"""Classification and task-specific models exposed by the vision package.

The detection / quantization subpackages are not included; everything else
follows tensorplay.vision.
"""

from .alexnet import *
from .convnext import *
from .densenet import *
from .efficientnet import *
from .googlenet import *
from .inception import *
from .mnasnet import *
from .mobilenetv2 import *
from .mobilenetv3 import *
from .regnet import *
from .resnet import *
from .shufflenetv2 import *
from .squeezenet import *
from .vgg import *
from .vision_transformer import *
from .swin_transformer import *
from .maxvit import *
from .optical_flow import *
from .segmentation import *
from .video import *

# The Weights and WeightsEnum are developer-facing utils that we make public
from ._api import (
    get_model,
    get_model_builder,
    get_model_weights,
    get_weight,
    list_models,
    Weights,
    WeightsEnum,
)
from ._manifest import (
    VISION_URI_SCHEME,
    VisionWeightArtifact,
    clear_manifest_cache,
    get_weight_artifact,
    list_weight_artifacts,
    load_vision_manifest,
    resolve_weight_uri,
)
from ._serve import serve_model, serve_vision_tower
