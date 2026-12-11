Stand-ins for packages that the project code imports but LDSum/HyRe never really uses:
  torch_geometric  (graph branch of modeling_longformer, commented out in forward)
  blobfile         (src/utils/dist_util.py reads checkpoints with bf.BlobFile -> plain local files)
  mpi4py           (src/utils/dist_util.py: single process, rank 0, world size 1)
This folder is APPENDED to sys.path, so an installed real package always wins; a stand-in is used only
when the package is missing. Multi-GPU MPI training (the original trainer_fast.py) needs the real mpi4py.
