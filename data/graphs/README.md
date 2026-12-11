# Graph learning data (ECML PKDD 2023)

Copied from https://github.com/ahippert/graphfactormodel (BSD 3-Clause),
commit 4b18c61, `data/`.

- `animals.mat`: 33 animals x 102 binary features (Osherson et al., 1991;
  Lake and Tenenbaum, 2010). `data` is features x animals, `names` the labels.
- `gps_up.npy`: daily vertical displacements of 22 GNSS receivers of the
  Piton de la Fournaise volcano observatory (OVPF-IPGP), January 2014 to
  March 2017, 1106 days; receivers x days, NaN for missing days. Station
  order: BOMG BORG CASG CRAG DERG DSRG ENCG ENOG FERG FJAG FOAG FREG GBNG GBSG
  GITG GPNG GPSG HDLG PRAG RVLG SNEG TRCG.

The `concepts` data set of the article is not public and is not here.
