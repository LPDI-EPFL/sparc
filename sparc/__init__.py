'''
SPARC pipeline steps.

Each step of the design pipeline is a class (or a few) configured with the
settings of that step, and a PipelineConfig holding the shared settings and
directory layout (sparc.config):

    sparc.backbone_generation  step 01 - LigandIsomerizer, DiffusionSweep
    sparc.backbone_scoring     step 02 - BackboneScorer, BackboneFilter, BundleSplitter
    sparc.multistate_design    step 03 - ReferenceBundle, MultistateInputBuilder,
                                          DesignPositionSelector, LigandMPNNJobWriter
    sparc.af2                  step 04 - MPNNFastaReader, AF2Filter (+ af2_prediction)
    sparc.af3                  step 05/06 - AF3InputBuilder, AF3StateAnalyzer, AF3Filter
    sparc.slurm                task files and slurm array scripts

The generic structure / analysis functions used by the steps are in utils/.
'''
