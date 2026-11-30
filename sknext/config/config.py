from yacs.config import CfgNode as CN
import os
import copy
from typing import Dict, Optional
from pathlib import Path


class SkNeXt_Config:
    """Own the default YACS configuration for data, models, and workflows.

    Provides independent configuration clones and initializes output paths
    from a job identifier. YAML overrides are applied by update_config.
    """
    def __init__(self, job_id:Optional[int|str]):
        """Construct all default configuration sections for job_id.

        Args:
            job_id: Identifier embedded in initial result paths, or None.
        """
        # 1. SYSTEM
        _C = CN()
        _C.SYSTEM = CN()
        _C.SYSTEM.DEVICE = 'gpu'
        _C.SYSTEM.CPU_THREADS = 0  # 0: automatically cap native threads per GPU process
        _C.SYSTEM.DISTRIBUTED_TIMEOUT_SECONDS = 21600  # allow large shared patch-store preparation
        # 2. PATH
        _C.PATHS = CN()
        _C.PATHS.RESULT_DIR = CN()
        _C.PATHS.RESULT_DIR.PATH = './result'
        _C.PATHS.RESULT_DIR.PATH_ = os.path.join(_C.PATHS.RESULT_DIR.PATH, "results", str(job_id))
        _C.PATHS.RESULT_DIR.OUTPUT_LOG = os.path.join(_C.PATHS.RESULT_DIR.PATH_, "log")
        _C.PATHS.RESULT_DIR.OUTPUT_CHART = os.path.join(_C.PATHS.RESULT_DIR.PATH_, "chart")
        _C.PATHS.RESULT_DIR.OUTPUT_RAW = os.path.join(_C.PATHS.RESULT_DIR.PATH_, "output_raw")
        _C.PATHS.RESULT_DIR.OUTPUT_INSTANCES = os.path.join(_C.PATHS.RESULT_DIR.PATH_, "output_instances")
        _C.PATHS.RESULT_DIR.OUTPUT_POST_PROCESSING = os.path.join(_C.PATHS.RESULT_DIR.PATH_, "output_post_processing")
        # Name of the folder where weights files will be stored/loaded from.
        _C.PATHS.CHECKPOINT_DIR = os.path.join(_C.PATHS.RESULT_DIR.PATH, "checkpoints")

        # 3. TASK
        _C.TASK = CN()
        # Options: "F", "P", "C", "A", "S.[channel]", or exclusively "SR".
        # "F" stands for "Foreground".
        # "P" stands for "Center part".
        # "C" stands for "Contour".
        # "A" stands for "Affinity".
        # "S.[channel]" stands for semantic segmentation channel. Example: S.spine, S.varicosity, S.soma, S.dendrite, S.axon
        _C.TASK.CHANNELS = ['F', 'P']
        # "F" channel options:
        #   "dilation": int. Default: 0.
        #   "erosion": int. Default: 0.
        # "P" channel options:
        #   "type": str. "skeleton", "centroid". Default: "skeleton".
        #   "skeleton_mode": "full", "main". Default: "full".
        #   For training/validation Zarr creation, skeletonization and "main" pruning are applied independently inside each cropped patch.
        #   "dilation": int. Default: 0.
        #   "erosion": int. Default: 0.
        # "C" channel options:
        #   "mode": str. "thick", "inner", "outer". Default: "inner".
        #   https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.find_boundaries
        # "A" channel options"
        #   "z_affinities": list of int, Default: [1]
        #   "y_affinities": list of int, Default: [1]
        #   "x_affinities": list of int, Default: [1]
        #   The length of x/y/z affinity lists should be equal.
        # "F" channel options:
        #   "dilation": int. Default: 0.
        #   "erosion": int. Default: 0.
        _C.TASK.CHANNELS_EXTRA_OPTS = [{}]
        # Weights to calculate loss when training network.
        _C.TASK.CHANNEL_WEIGHTS = (1, 1)
        # 2.2.1. WATERSHED
        _C.TASK.WATERSHED = CN()
        # List of channels to create seed. if not provided will be determined automatically.
        _C.TASK.WATERSHED.SEED_CHANNELS = []
        # Thresholds for the seed channels. List of float between 0 and 1.
        # If not provided or "auto" will be automatically calculated based on Otsu thresholding.
        _C.TASK.WATERSHED.SEED_CHANNELS_THRESH = []
        # Channel as the topographic surface to grow the seeds. If not provided will be determined automatically.
        _C.TASK.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL = ""
        # List of channels to be set as growth masks.
        _C.TASK.WATERSHED.GROWTH_MASK_CHANNELS = []
        # Thresholds for growth masks. List of float between 0 and 1.
        # If not provided or "auto" will be automatically calculated.
        _C.TASK.WATERSHED.GROWTH_MASK_CHANNELS_THRESH = []

        # 3. SR image restoration (deconvolution + denoising + super-resolution).
        # Enabled exclusively by TASK.CHANNELS: ["SR"]. 1/2/4 scale XY only.
        _C.SR = CN()
        _C.SR.UPSAMPLE = 1
        # Empty: normalize each complete raw/GT image independently using its
        # own min/max, for both integer and float TIFFs. Never share extrema
        # across files or normalize individual patches. Explicit [min,max]
        # overrides automatic per-image scaling.
        _C.SR.RAW_RANGE = []
        _C.SR.GT_RANGE = []
        _C.SR.RESCALE_GT = True
        _C.SR.OUTPUT_CLIP = True
        _C.SR.LOSS_L1_WEIGHT = 1.0
        _C.SR.LOSS_MSE_WEIGHT = 0.1
        _C.SR.LOSS_EDGE_WEIGHT = 0.05
        # Legacy SR-only options, mapped to the shared AUGMENTOR at training time.
        # Prefer AUGMENTOR.GAUSSIAN_NOISE/NOISE_STD and G_BLUR/G_SIGMA.
        _C.SR.AUGMENT_NOISE_STD = 0.0
        _C.SR.AUGMENT_BLUR_SIGMA = 0.0
        _C.SR.INFER = CN()
        # SR patch context comes from DATA.INFER.PADDING; block I/O sizes come
        # from DATA.INFER.BLOCK_FACTOR and BLOCK_CENTRAL_FACTOR.
        # Halo voxels on each input patch; only central voxels are committed.
        _C.SR.INFER.OVERWRITE = False
        # Resume interrupted tiled inference from an atomic per-volume manifest.
        _C.SR.INFER.RESUME = True
        # If TIFF/IMS lacks voxel-size metadata, specify physical ZYX sizes here.
        _C.SR.INFER.VOXEL_SIZE = []

        # 4. DATA
        _C.DATA = CN()
        # CPU processes for instance/semantic TIFF-to-Zarr patch preparation.
        # 0: automatic (up to 8 available CPUs); 1: serial; >1: explicit count.
        _C.DATA.CONVERSION_WORKERS = 0
        # Patch size, "ZYXC"
        _C.DATA.PATCH_SIZE = (32, 256, 256, 1)
        # Whether to reshape the dimensions that does not satisfy the patch shape selected by padding it with reflect.
        _C.DATA.REFLECT_TO_COMPLETE_SHAPE = True
        # 4.1. NORMALIZATION
        _C.DATA.NORMALIZATION = CN()
        _C.DATA.NORMALIZATION.ENABLE = True
        # Whether to apply a percentage clip before normalization.
        _C.DATA.NORMALIZATION.PERC_CLIP = CN()
        _C.DATA.NORMALIZATION.PERC_CLIP.ENABLE = False
        # Lower and upper bound for percentile clip. A float between 0 and 100.
        _C.DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC = -1.0
        _C.DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC = -1.0
        # Normalization methods. Options: "scale_range", 'zero_mean_unit_variance'.
        _C.DATA.NORMALIZATION.TYPE = "zero_mean_unit_variance"
        # All training/validation/inference images are normalized per padded patch.
        _C.DATA.NORMALIZATION.SCOPE = "patch"
        # 4.2. TRAIN
        _C.DATA.TRAIN = CN()
        # PATH organization
        # --- raw
        #   - xxx_0000.tif
        #   - xxx_0001.tif
        #   - xxx_0002.tif
        #   - ...
        _C.DATA.TRAIN.PATH = "./raw/"
        # PATH organization
        # --- label
        #   - xxx_gt_0000.tif
        #   - xxx_gt_0001.tif
        #   - xxx_gt_0002.tif
        #   - ...
        #   - xxx_gt_0000.[channel_name00].tif
        #   - xxx_gt_0001.[channel_name00].tif
        #   - xxx_gt_0002.[channel_name00].tif
        #   - ...
        #   - xxx_gt_0000.[channel_name01].tif
        #   - xxx_gt_0001.[channel_name01].tif
        #   - xxx_gt_0002.[channel_name01].tif
        #   - ...
        _C.DATA.TRAIN.GT_PATH = "./label/"
        # Percentage of overlap in (z,y,x) when cropping. Tuple of floats between range [0, 1).
        _C.DATA.TRAIN.OVERLAP = (0.25, 0.25, 0.25)
        # Padding to be done in (z,y,x). Useful to avoid patch 'border effect'. Tuples of ints.
        _C.DATA.TRAIN.PADDING = (0, 0, 0)
        # 4.2.1 FILTERS
        _C.DATA.TRAIN.FILTER = CN()
        # Use filters to filter out unwanted TRAINING patches before they are
        # written into train.ome.zarr. Validation patches are not filtered.
        _C.DATA.TRAIN.FILTER.ENABLE = False
        # Properties used to filter one patch. Supported: ['mean', 'label_mean'].
        # mean: mean intensity of the original raw patch (before normalization).
        # label_mean: fraction of voxels occupied by any non-zero original GT label.
        _C.DATA.TRAIN.FILTER.PROPS = ['label_mean']
        # Threshold values corresponding one-to-one with PROPS.
        _C.DATA.TRAIN.FILTER.VALUES = [1e-6]
        # Comparison signs corresponding one-to-one with PROPS.
        # Options: 'gt' (>), 'ge' (>=), 'lt' (<), 'le' (<=).
        # When several filters are provided, all conditions must be satisfied.
        _C.DATA.TRAIN.FILTER.SIGNS = ['gt']
        # 4.3. VALIDATE
        _C.DATA.VAL = CN()
        _C.DATA.VAL.PATH = "./raw/"
        _C.DATA.VAL.GT_PATH = "./label/"
        # Percentage of overlap in (z,y,x) when cropping. Tuple of floats between range [0, 1).
        _C.DATA.VAL.OVERLAP = (0, 0, 0)
        # Padding to be done in (z,y,x). Useful to avoid patch 'border effect'. Tuples of ints.
        _C.DATA.VAL.PADDING = (0, 0, 0)
        # 4.3. INFER
        _C.DATA.INFER = CN()
        # Semantic-only context halo; empty selects half the spatial patch.
        _C.DATA.INFER.HALO = []
        _C.DATA.INFER.PATH = "./raw/"
        # Level-0 input voxel ranges [[z0,z1], [y0,y1], [x0,x1]], stop exclusive.
        # Empty selects the full image. Outputs are cropped to the selected region.
        _C.DATA.INFER.REGION_ZYX = []
        _C.DATA.INFER.GT_PATH = "./label/"
        # Optional output path for float32 model probability maps.
        # Empty string: create a sibling of the uint16 result, with '_raw' suffix.
        # A directory: write result<job_id>_raw.ome.zarr inside that directory.
        # A *.zarr path: write to that exact OME-Zarr store.
        _C.DATA.INFER.RAW_OUTPUT_PATH = ""
        # Infer log
        _C.DATA.INFER.INFER_LOG = os.path.join(Path(_C.DATA.INFER.PATH).parent, "infer_log")
        # Whether to write results into original "hdf5"/"imaris"/"ome-zarr" files.
        _C.DATA.INFER.RESULT_INTO_FILE = False
        # Index of channel in "hdf5"/"imaris"/"ome-zarr" file used when inferring.
        _C.DATA.INFER.CHANNEL = [0]
        # Name of channel created in "hdf5"/"imaris"/"ome-zarr" file to save results.
        _C.DATA.INFER.CHANNEL_NAME = "result0"
        # Percentage of overlap in (z,y,x) when cropping. Tuple of floats between range [0, 1).
        # All prediction workflows blend overlapping patches. For SR, overlap is
        # measured against PATCH_SIZE and applied after cropping PADDING borders;
        # PATCH_SIZE - 2 * PADDING - overlap_voxels must remain positive.
        _C.DATA.INFER.OVERLAP = (0.25, 0.25, 0.25)
        # Padding to be done in (z,y,x). Useful to avoid patch 'border effect'. Tuples of ints.
        _C.DATA.INFER.PADDING = (0, 0, 0)
        # Full block size (including halo) in patches, ZYX.
        # The per-side halo is computed automatically by Base_Workflow:
        # (BLOCK_FACTOR - BLOCK_CENTRAL_FACTOR) * PATCH_SIZE[:3] / 2.
        _C.DATA.INFER.BLOCK_FACTOR = (8, 6, 6)
        # Non-overlapping central region written to the output, in patches, ZYX.
        # Choose a smaller central factor to enable halo-based instance ID matching.
        _C.DATA.INFER.BLOCK_CENTRAL_FACTOR = (7, 5, 5)
        # Order of the axes of the image when using Zarr/hdf5 images.
        _C.DATA.INFER.INPUT_AXES_ORDER = "TCZYX"
        # 4.3.1 SKELETON
        _C.DATA.INFER.SKELETON_PATH = "./skeleton/"

        # 5. AUGMENTOR
        _C.AUGMENTOR = CN()
        # Flag to activate AUGMENTOR
        _C.AUGMENTOR.ENABLE = True
        # Probability of each transformation
        _C.AUGMENTOR.DA_PROB = 0.5
        # Flag to shuffle the training data on every epoch
        _C.AUGMENTOR.SHUFFLE_TRAIN_DATA_EACH_EPOCH = True
        # Flag to shuffle the validation data on every epoch
        _C.AUGMENTOR.SHUFFLE_VAL_DATA_EACH_EPOCH = False
        # Cut out one subregion.
        _C.AUGMENTOR.CUT_OUT = False
        # interior (legacy), edge-attached cuboid, full-face slab, or equal mixed.
        _C.AUGMENTOR.CUT_OUT_GEOMETRY = "mixed"
        # Maximum cut-out side length as a fraction of each spatial patch axis.
        _C.AUGMENTOR.CUT_OUT_SIZE = 0.50
        # Replacement intensity quantiles (fractions): 0.05 = 5th percentile.
        _C.AUGMENTOR.CUT_OUT_INTENSITY_RANGE = (0.0, 0.01)
        # Random rotation between a defined range
        _C.AUGMENTOR.RANDOM_ROT = False
        # Range of random rotations
        _C.AUGMENTOR.RANDOM_ROT_RANGE = (-180, 180)
        # Apply shear to images
        _C.AUGMENTOR.SHEAR = False
        # Shear range. Expected value range is around [-360, 360], with reasonable values being in the range of [-45, 45].
        _C.AUGMENTOR.SHEAR_RANGE = (-20, 20)
        # Apply zoom to images
        _C.AUGMENTOR.ZOOM = False
        # Zoom range. Scaling factor to use, where 1.0 denotes “no change” and 0.5 is zoomed out to 50 percent of the original size.
        _C.AUGMENTOR.ZOOM_RANGE = (0.9, 1.1)
        # Whether to apply or not zoom in Z axis (for 3D volumes).
        _C.AUGMENTOR.ZOOM_IN_Z = False
        # Apply shift
        _C.AUGMENTOR.SHIFT = False
        # Shift range. Translation as a fraction of the image height/width (x-translation, y-translation), where 0 denotes
        # “no change” and 0.5 denotes “half of the axis size”.
        _C.AUGMENTOR.SHIFT_RANGE = (0.1, 0.2)
        # How to fill up the new values created with affine transformations (rotations, shear, shift and zoom).
        # Only keep modes common to skimage & scipy: 'constant', 'reflect', 'wrap' and 'symmetric
        # Dropped 'edge'/'nearest' for simplicity
        _C.AUGMENTOR.AFFINE_MODE = "reflect"
        # Make vertical flips
        _C.AUGMENTOR.VFLIP = False
        # Make horizontal flips
        _C.AUGMENTOR.HFLIP = False
        # Make z-axis flips
        _C.AUGMENTOR.ZFLIP = False
        # Elastic transformations
        _C.AUGMENTOR.ELASTIC = False
        # Strength of the distortion field. Higher values mean that pixels are moved further with respect to the distortion
        # field's direction. Set this to around 10 times the value of sigma for visible effects.
        _C.AUGMENTOR.E_ALPHA = (12, 16)
        # Standard deviation of the gaussian kernel used to smooth the distortion fields.  Higher values (for 128x128 images
        # around 5.0) lead to more water-like effects, while lower values (for 128x128 images around 1.0 and lower) lead to
        # more noisy, pixelated images. Set this to around 1/10th of alpha for visible effects.
        _C.AUGMENTOR.E_SIGMA = 4
        # Parameter that defines the handling of newly created pixels with the elastic transformation
        _C.AUGMENTOR.E_MODE = "constant"
        # Gaussian blur
        # Raw-only Gaussian acquisition noise (normalized image units).
        _C.AUGMENTOR.GAUSSIAN_NOISE = False
        _C.AUGMENTOR.NOISE_STD = (0.0, 0.03)
        _C.AUGMENTOR.G_BLUR = False
        # Standard deviation of the gaussian kernel. Values in the range 0.0 (no blur) to 3.0 (strong blur) are common.
        _C.AUGMENTOR.G_SIGMA = (1.0, 2.0)
        # To blur an image by computing median values over neighbourhoods
        _C.AUGMENTOR.MEDIAN_BLUR = False
        # Median blur kernel size
        _C.AUGMENTOR.MB_KERNEL = (3, 7)
        # Gamma contrast
        _C.AUGMENTOR.GAMMA_CONTRAST = False
        # Exponent for the contrast adjustment. Higher values darken the image
        _C.AUGMENTOR.GC_GAMMA = (0.8, 1.5)
        # To apply brightness changes to images
        _C.AUGMENTOR.BRIGHTNESS = False
        # Strength of the brightness range.
        _C.AUGMENTOR.BRIGHTNESS_FACTOR = (-0.05, 0.05)
        # To apply contrast changes to images
        _C.AUGMENTOR.CONTRAST = False
        # Strength of the contrast change range.
        _C.AUGMENTOR.CONTRAST_FACTOR = (-0.1, 0.1)
        # # To fill one or more rectangular areas in an image using a fill mode
        # _C.AUGMENTOR.CUTOUT = False
        # # Range of number of areas to fill the image with. Reasonable values between range [0,4]
        # _C.AUGMENTOR.COUT_NB_ITERATIONS = (1, 3)
        # # Size of the areas in % of the corresponding image size
        # _C.AUGMENTOR.COUT_SIZE = (0.05, 0.3)
        # # Value to fill the area of cutout
        # _C.AUGMENTOR.COUT_CVAL = 0.0
        # # Apply cutout to the segmentation mask
        # _C.AUGMENTOR.COUT_APPLY_TO_MASK = False
        # # To apply cutblur operation
        # _C.AUGMENTOR.CUTBLUR = False
        # # Size of the region to apply cutblur
        # _C.AUGMENTOR.CBLUR_SIZE = (0.2, 0.4)
        # # Range of the downsampling to be made in cutblur
        # _C.AUGMENTOR.CBLUR_DOWN_RANGE = (2, 8)
        # # Whether to apply cut-and-paste just LR into HR image. If False, HR to LR will be applied also (see Figure 1
        # # of the paper https://arxiv.org/pdf/2004.00448.pdf)
        # _C.AUGMENTOR.CBLUR_INSIDE = True
        # # Apply cutmix operation
        # _C.AUGMENTOR.CUTMIX = False
        # # Size of the region to apply cutmix
        # _C.AUGMENTOR.CMIX_SIZE = (0.2, 0.4)
        # # Apply noise to a region of the image
        # _C.AUGMENTOR.CUTNOISE = False
        # # Range to choose a value that will represent the % of the maximum value of the image that will be used as the std
        # # of the Gaussian Noise distribution
        # _C.AUGMENTOR.CNOISE_SCALE = (0.05, 0.1)
        # # Number of areas to fill with noise
        # _C.AUGMENTOR.CNOISE_NB_ITERATIONS = (1, 3)
        # # Size of the regions
        # _C.AUGMENTOR.CNOISE_SIZE = (0.2, 0.4)

        # 6. MODEL
        _C.MODEL = CN()
        # 5.1. ARCHITECTURE
        _C.MODEL.ARCHITECTURE = "unext_v2"
        # Number of feature maps on each level of the network.
        _C.MODEL.FEATURE_MAPS = [16, 32, 64, 128, 256]
        # Downsampling to be made in Z. When facing anysotropic datasets set it to get better performance.
        _C.MODEL.Z_DOWN = [1, 1, 2, 2]
        # Downsampling to be made in XY. When facing anysotropic datasets set it to get better performance.
        _C.MODEL.YX_DOWN = [2, 2, 2, 2]
        # For each level of the model (U-Net levels), set to true or false if the dimensions of the feature maps are isotropic.
        _C.MODEL.ISOTROPY = [True, True, True, True, True]
        # Number of ConvNeXtBlocks in each level.
        _C.MODEL.CONVNEXT_LAYERS = [2, 2, 2, 2, 2]  # CONVNEXT_LAYERS
        # Maximum Stochastic Depth probability for the U-NeXt model.
        _C.MODEL.CONVNEXT_SD_PROB = 0.1
        # Size of the stem kernel in the U-NeXt model.
        _C.MODEL.CONVNEXT_STEM_K_SIZE = 2
        # 5.2. CHECKPOINT
        _C.MODEL.LOAD_CHECKPOINT = False
        # False: strict model tensor/shape check (safe for inference).
        # True: load all matching tensors, leave missing or mismatched layers
        # randomly initialized with explicit warnings. Verify before production.
        _C.MODEL.CHECKPOINT_ALLOW_PARTIAL = True
        # Optional checkpoint to READ, independent of the current run's output.
        # Set when fine-tuning or inferring with a checkpoint from another run.
        _C.MODEL.CHECKPOINT_INPUT_PATH = ""
        # Optional semantic-only checkpoint destination (input defaults to it).
        _C.MODEL.CHECKPOINT = ""

        # 7. LOSS
        _C.LOSS = CN()

        # 8. TRAIN
        _C.TRAIN = CN()
        _C.TRAIN.ENABLE = False
        # Semantic-only runner options.
        _C.TRAIN.NUM_WORKERS = -1  # -1: CPU-budgeted automatic loading workers per GPU
        _C.TRAIN.PREFETCH_FACTOR = 1
        _C.TRAIN.AMP = True
        _C.TRAIN.BCE_WEIGHT = 1.0
        _C.TRAIN.DICE_WEIGHT = 1.0
        _C.TRAIN.AUTO_BALANCE = True
        # True: exact epoch-boundary resume from *_latest.pth, including optimizer,
        # scheduler, RNG states and early-stopping status. False: start a new run.
        _C.TRAIN.RESUME = False
        # All three training workflows: reuse unchanged converted patch stores.
        # Stores rebuild automatically when source file paths, sizes,
        # mtimes or conversion settings change. Legacy stores rebuild once.
        _C.TRAIN.REUSE_PATCH_STORES = False
        # Optimizer. Options: "SGD", "ADAM" or "ADAMW"
        _C.TRAIN.OPTIMIZER = "ADAMW"
        # Learning rate
        _C.TRAIN.LR = 5.E-4
        # Weight decay
        _C.TRAIN.W_DECAY = 0.02
        # Coefficients used for computing running averages of gradient and its square. Used in ADAM and ADAMW optmizers
        _C.TRAIN.OPT_BETAS = (0.9, 0.999)
        # Batch size
        _C.TRAIN.BATCH_SIZE = 2
        # All training workflows: probe CUDA memory instead of manual sizing.
        _C.TRAIN.AUTO_BATCH_SIZE = False
        _C.TRAIN.AUTO_BATCH_MAX_PER_GPU = 64
        _C.TRAIN.AUTO_BATCH_MEMORY_FRACTION = 0.75
        # Number of epochs to train the model
        _C.TRAIN.EPOCHS = 1000
        # Epochs to wait with no validation data improvement until the training is stopped
        _C.TRAIN.PATIENCE = 100
        # 7.1. LR Scheduler
        _C.TRAIN.LR_SCHEDULER = CN()
        # Ooptions: "warmupcosine", "one_cycle"
        _C.TRAIN.LR_SCHEDULER.NAME = "warmupcosine"
        # Lower bound on the learning rate used in "warmupcosine"
        _C.TRAIN.LR_SCHEDULER.MIN_LR = 1.E-6
        # Epochs to do the warming up in "warmupcosine".
        _C.TRAIN.LR_SCHEDULER.WARMUP_COSINE_DECAY_EPOCHS = 5

        # 9. INFERENCE
        _C.INFER = CN()
        _C.INFER.ENABLE = False
        # Semantic-only inference: scalar or one threshold per S.* channel.
        _C.INFER.THRESHOLD = 0.5
        # Export semantic-only sigmoid probabilities as float32 in [0, 1].
        _C.INFER.SAVE_PROBABILITIES = False
        _C.INFER.SKIP_ZERO_PATCHES = True
        _C.INFER.ZERO_FILL_MODE = "reflect"  # uint8/uint16 inputs: percentile or reflect
        _C.INFER.MASK_ZERO_OUTPUT = True
        _C.INFER.AMP = True
        _C.INFER.BATCH_SIZE = 0  # 0: divide TRAIN.BATCH_SIZE over GPU workers (at least one)
        # Forward-only CUDA probing, independently in each inference GPU worker.
        _C.INFER.AUTO_BATCH_SIZE = False
        _C.INFER.AUTO_BATCH_MAX_PER_GPU = 64
        _C.INFER.AUTO_BATCH_MEMORY_FRACTION = 0.75
        _C.INFER.PARALLEL_BLOCKS = True
        # 'uint16': watershed + semantic labels (legacy name); actual stored dtype
        #           is uint32 when skeleton-free instance labeling is enabled.
        # 'float32': sigmoid probability channels only (no watershed).
        # 'both': independent uint16 and float32 OME-Zarr outputs.
        _C.INFER.OUTPUT_MODE = "uint16"
        # When skeleton mode is enabled, optionally save float32 probabilities
        # in blocks without SWCs. Ignored when SKELETON.ENABLE is False, since all
        # blocks are processed in that mode.
        _C.INFER.RAW_ALL_BLOCKS = False
        # SWC-free segmentation: assign unique global uint32 IDs to watershed
        # instances using the SAME block halo as inference. The halo is computed
        # in Base_Workflow as (BLOCK_FACTOR - BLOCK_CENTRAL_FACTOR) * PATCH_SIZE / 2.
        # No separate instance-segmentation halo parameter is needed.
        # Overlap thresholds control ID reuse, not the geometric halo size.
        # Matching is conservative and is NOT a replacement for neuron tracing.
        _C.INFER.STITCH_MIN_OVERLAP_VOXELS = 16
        _C.INFER.STITCH_MIN_FRACTION = 0.5
        # 8.1. SKELETON
        _C.INFER.SKELETON = CN()
        # True: selective SWC-guided reading and SWC-ID watershed markers.
        # False: process EVERY image block without loading SWCs, derive seeds
        # from predicted channels, and assign/stitch global uint32 instance IDs.
        _C.INFER.SKELETON.ENABLE = True
        # 8.2.
        # Deprecated/unused; use INFER.OUTPUT_MODE instead.
        # _C.INFER.SAVE_MODEL_RAW_OUTPUT = False
        # 8.3. POST-PROCESSING
        _C.INFER.POST_PROCESSING = CN()
        _C.INFER.POST_PROCESSING.ENABLE = False
        # Options: "dilation", "erosion", "fill_holes", "remove_small", "remove_large".
        _C.INFER.POST_PROCESSING.OPERATIONS = ["fill_holes", "remove_small"]
        _C.INFER.POST_PROCESSING.VALUES = [None, 100]

        self._C = _C

    def get_cfg_defaults(self) -> CN:
        """Return a cloned CfgNode so callers can edit defaults independently."""
        return self._C.clone()

    def to_dict(self):
        """Return a shallow dictionary of the root configuration sections.

        Nested sections remain CfgNode objects shared with this configuration.
        """
        return dict(self._C)

    def copy(self):
        """Return a deep copy of this configuration wrapper and its nested values."""
        return copy.deepcopy(self)

    def __str__(self):
        """Return the string representation of this wrapper's attribute dictionary."""
        return str(self.__dict__)

    def __repr__(self):
        """Return this wrapper's attribute dictionary as its diagnostic representation."""
        return str(self.__dict__)


def load_config(config:str) ->Dict:
    """
    Load dict from yaml config file.
    :param
    config: str, yaml file path
    :return:
    """
    config_path = Path(config)
    assert config_path.exists(), "Config file does not exist."
    assert config_path.suffix in [".yaml", ".yml"], "Config file extension must be .yaml or .yml."
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = CN.load_cfg(f)
    assert isinstance(cfg, CN), "Config file type is not CN."
    return cfg


def update_config(cfg:CN, new_cfg:CN, job_id:Optional[str|int]) -> CN:
    """Merge known override keys into cfg and recompute job-specific output paths.

    Args:
        cfg: Base CfgNode, modified in place and defrosted if necessary.
        new_cfg: Override CfgNode; unknown keys are rejected.
        job_id: Identifier used in result, log, and checkpoint directories.

    Returns:
        The updated base configuration. Override values are deep-copied.

    Raises:
        KeyError: An override names a key absent from the defaults.
    """
    assert isinstance(cfg, CN) and isinstance(new_cfg, CN), "Config type is not CN."
    if cfg.is_frozen():
        cfg.defrost()

    def _update_recursive(base_cfg: CN, override_cfg: CN, prefix: str = ""):
        """Recursively copy override_cfg values into base_cfg.

        Both arguments are configuration nodes. prefix tracks the dotted location
        for unknown-key errors; updates modify the base node in place.
        """
        for key, value in override_cfg.items():
            full_key = f"{prefix}.{key}" if prefix else key

            if key not in base_cfg:
                raise KeyError(
                    f"Unknown config key: {full_key}. "
                    f"Please check whether this key exists in default Config."
                )

            base_value = base_cfg[key]

            if isinstance(base_value, CN) and isinstance(value, CN):
                _update_recursive(base_value, value, full_key)
            else:
                base_cfg[key] = copy.deepcopy(value)
    custom_infer_log = "DATA" in new_cfg and "INFER" in new_cfg.DATA and "INFER_LOG" in new_cfg.DATA.INFER
    _update_recursive(cfg, new_cfg)
    cfg.PATHS.RESULT_DIR.PATH_ = os.path.join(cfg.PATHS.RESULT_DIR.PATH, "results", str(job_id))
    cfg.PATHS.RESULT_DIR.OUTPUT_LOG = os.path.join(cfg.PATHS.RESULT_DIR.PATH_, "log")
    if not custom_infer_log:
        cfg.DATA.INFER.INFER_LOG = os.path.join(Path(cfg.DATA.INFER.PATH).parent, "infer_log")
    cfg.PATHS.RESULT_DIR.OUTPUT_CHART = os.path.join(cfg.PATHS.RESULT_DIR.PATH_, "chart")
    cfg.PATHS.RESULT_DIR.OUTPUT_RAW = os.path.join(cfg.PATHS.RESULT_DIR.PATH_, "output_raw")
    cfg.PATHS.RESULT_DIR.OUTPUT_INSTANCES = os.path.join(cfg.PATHS.RESULT_DIR.PATH_, "output_instances")
    cfg.PATHS.RESULT_DIR.OUTPUT_POST_PROCESSING = os.path.join(cfg.PATHS.RESULT_DIR.PATH_, "output_post_processing")
    cfg.PATHS.CHECKPOINT_DIR = os.path.join(cfg.PATHS.RESULT_DIR.PATH_, "checkpoints")
    return cfg



