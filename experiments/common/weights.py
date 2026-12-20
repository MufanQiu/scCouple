"""Where the experiment code reads the released weights, and how it recognises them.

The model repository publishes every weight as ``model.safetensors`` with a ``config.json`` (the encoder also with its
gene list ``genes.tsv``).  The experiment modules read the formats of the original runs instead: torch checkpoints
with the state dict and the fields their loaders use, under the work locations of the steps that wrote them.  The
preparation step ``scripts/prepare_work.py`` writes those files from the released ones; the functions below name the
two files of the encoder that the steps building the core package's codec pass to ``build_codec``.

Several modules check that a checkpoint is the one the paper's runs used by comparing a digest with a recorded value:
the SHA-256 of the original checkpoint file, kept as a constant or in the record of an earlier step.  A prepared file
holds the same tensors but not the same bytes (the original files also carried training records and run paths), so
these checks also accept a file whose state dict has the content digest of the published weights that the recorded
digest names.  The content digest (``state_dict_sha256``) is SHA-256 over the sorted keys with each tensor's dtype,
shape and raw bytes; its one implementation is in the core package (``cellworldmodel.training.checkpointing``).
``PUBLISHED`` maps the file digest of each original checkpoint whose weights are released to its path in the model
repository and its content digest; the encoder's entry is read from the core package's codec registry, which checks
the encoder by the same content digest.  Any other checkpoint is refused, as before.
"""
from __future__ import annotations

from pathlib import Path

from experiments.common import paths
from experiments.common.io import sha


def encoder_checkpoint() -> Path:
    """The encoder checkpoint in the format ``build_codec`` reads.

    The preparation step writes this file from the released ``encoder/model.safetensors`` and ``encoder/config.json`` of
    the model repository; the codec refuses it unless the content digest of its state dict equals the digest registered
    for the encoder.
    """
    return paths.work('weights', 'encoder', 'codec.pt')


def gene_vocabulary() -> Path:
    """The encoder's gene vocabulary in the format ``build_codec`` reads (parquet, column ``canonical_gene``).

    The preparation step writes this file from the released ``encoder/genes.tsv`` of the model repository.
    """
    return paths.work('weights', 'encoder', 'gene_vocab.parquet')


def _encoder_entry() -> dict[str, tuple[str, str]]:
    from cellworldmodel.foundation.codec import get_codec_spec
    registered = get_codec_spec('n2nxe128').default_kwargs
    return {registered['checkpoint_sha256']: ('encoder/model.safetensors', registered['state_dict_sha256'])}


# file SHA-256 of the original checkpoint -> (path of its weights in the model repository, content digest of its state
# dict); computed from the original checkpoints and confirmed on the released safetensors files
PUBLISHED: dict[str, tuple[str, str]] = {
    **_encoder_entry(),
    '1b855c468639d08e2fb7d273c63cfcc750f2704f152ba64464f89f859e2d20c1':
        ('dynamics/pretrained/model.safetensors', 'ba7e80e947a3060a7fe7528f906c6a9a4cc7673817599eaa0976d3063fd9f646'),
    '8bd51e5b9c129149395994b9f7d40bfc7d5ab04c0ba538868562ad14953a34a3':
        ('per_cell_fate/larry/round_0/seed_0/model.safetensors',
         '68aee49d6439a2e0daf30dcf2436e6b4c5454620f7412e410bf7331b496d84a8'),
    'a49300187a488f2d7cae9e104e8af35cf711d3a29b0f70985d6b157581be17ca':
        ('per_cell_fate/larry/round_0/seed_1/model.safetensors',
         '178b77989c04dbbeca09802d591e4e687a2da568b4e664ed336031a3ae5da239'),
    '1d31a508a61e0f19d05e7868759f69f3ff187d65b6d29f18ac4ce00b3eb77e1e':
        ('per_cell_fate/larry/round_0/seed_2/model.safetensors',
         '65efc5b0a6df67569d6f6e730fd440ac99f1fadc47f2e50fb26266e446cd289c'),
    '67f4f4222f2936bd3a4b7fe2a1dbcadbbb98cb1e563be275177e1dfe8b297161':
        ('per_cell_fate/larry/round_1/seed_0/model.safetensors',
         'c1eb95065f5b1c06c7376b5942f7d072df27dc2cfe4bfef34f7cb98a11b2c63b'),
    '258eb848ebf0365548c7e23b9eae23480ab873588116036157602b73f6732156':
        ('per_cell_fate/larry/round_1/seed_1/model.safetensors',
         'ae475a48cfa0b5634185faa4ae49c3ab0599d5b65dc5b3daddd193cd824aaead'),
    'ad2c0417cf5fc97e90437c11f0a011fde2b7d62d5f5e918bfca605bf292ca461':
        ('per_cell_fate/larry/round_1/seed_2/model.safetensors',
         '6c32ce2170e7ec2e96e57cd65e781583e6be898d123afb02804738258aa2b35e'),
    '1b88bb8d6d21e858837315fd7004d2da26ae10b844cb08aa218e375f2b7e007e':
        ('per_cell_fate/larry/round_2/seed_0/model.safetensors',
         '9a69de184a9c2f311dce4fed8158ac925a8862b7d08561df131d32371d7ca069'),
    '53ae3e0735bb25c713f23a3b5b37b488c4d871dbf1434b8dfe2ee1203ec68c1c':
        ('per_cell_fate/larry/round_2/seed_1/model.safetensors',
         'f85658006979fd2d7d00ca11284035500ab6728a0a2056722864c568aa4b6f37'),
    '0ee7bdbc22a33af5eabfde6a17f76b1f87124568dc5de0eb511b34e8bf985a2b':
        ('per_cell_fate/larry/round_2/seed_2/model.safetensors',
         '6921a9ef3d20a46304ab37664ac2f5bc99c91bae6ed723db05da2779ea8bc7cb'),
    'be41100bacb1a6ed7f96691d4dc8125f4db0096903077b7ebc498f360c6fd56a':
        ('per_cell_fate/celltag_multi/round_0/seed_0/model.safetensors',
         'ba7526d9b297bf2e7dbc885d8d1530c3ec335526c1cef359284e7ca2c1b93d67'),
    '7a198ddc1edc2b17e1373125a67b444ca5ce6a04e33f75dac95e01419bf51b80':
        ('per_cell_fate/celltag_multi/round_0/seed_1/model.safetensors',
         '8af96a8230d4350a034803b1612d0a81709af3b27951251d4d234de715981776'),
    '805ba7897e92c5e6392b584b71921e0ca79b117ba20db2ab783aaca3f02e3a51':
        ('per_cell_fate/celltag_multi/round_0/seed_2/model.safetensors',
         '21af489504e6767137a23261906c7bb0d1cffd8dc69e9305a330f6b3822c01e9'),
    'c4065cf378bd2586463aa0e6537073dd27e3c1ca9c7794ef79cf8e40d92286d0':
        ('per_cell_fate/celltag_multi/round_1/seed_0/model.safetensors',
         '08431ad07e8e601bfb14eed252a009a934b52efc7fefc4d52c9b8373d0d23ca6'),
    'f1b6ec22e7ddf9784e7c0f56c4924128dac5cba0bdd4cc85c82ca4e4de4cdcc0':
        ('per_cell_fate/celltag_multi/round_1/seed_1/model.safetensors',
         '2aab89218b2f5ea0d79f7db298ea2bdff93f4ee815ee5a1a7e33b56f24c37bc5'),
    'c2fac3b4ee4ed8568e7356c92c002425c67a7593dcd7d40dd444b83202ffc38a':
        ('per_cell_fate/celltag_multi/round_1/seed_2/model.safetensors',
         'fe22b4bcdfbfa2a64f8bbb979a85c8d3192a40a6f6474975cb39415c6982728f'),
    '4ef12151cc45416de0fb6ac85a1bcf9c77d473094a9b9059ff7d80d85e1d0137':
        ('per_cell_fate/celltag_multi/round_2/seed_0/model.safetensors',
         '48078a2c87eb3b71cd8192de1a6ef38c8044dc0188751e10a097962a62f9c1fb'),
    'a497e08fb1894cd7027fa3e1d85ca02c7d741f708be584215526f9849f587352':
        ('per_cell_fate/celltag_multi/round_2/seed_1/model.safetensors',
         '71341dc5117de46c34cc728dd5c7fc9db7fb2d9ee6b5326770f65c0509643bc5'),
    '367b8353a535f4435da0aefce5268a5533ac08d0e549a7b6e8c52be968fcc551':
        ('per_cell_fate/celltag_multi/round_2/seed_2/model.safetensors',
         'e26747a49094e5ca638fcd56c31ccca42ab47d8b6f02619558ef262de04fc1b6'),
}


def state_dict_sha256(state_dict) -> str:
    """Content digest of a state dict (the core package's implementation)."""
    from cellworldmodel.training.checkpointing import state_dict_sha256 as digest
    return digest(state_dict)


def checkpoint_state_dict(path):
    """The state dict a checkpoint file holds: every tensor of a safetensors file, or the ``model_state_dict``
    (generators) or ``state_dict`` (encoders) of a torch checkpoint, or the checkpoint itself when it is a plain state
    dict."""
    path = Path(path)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path), device='cpu')
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('model_state_dict', 'state_dict'):
        if isinstance(ck, dict) and key in ck:
            return ck[key]
    return ck


def checkpoint_state_dict_sha256(path) -> str:
    """Content digest of the state dict a checkpoint file holds."""
    return state_dict_sha256(checkpoint_state_dict(path))


def same_weights(path, recorded_sha256: str) -> bool:
    """True when the checkpoint at ``path`` holds the weights that a recorded file digest names: the file has that
    digest (the original checkpoint, or a file an earlier step of the same run recorded), or the digest is that of an
    original checkpoint whose weights are released and the file's state dict has their content digest."""
    if sha(path) == recorded_sha256:
        return True
    entry = PUBLISHED.get(recorded_sha256)
    return entry is not None and checkpoint_state_dict_sha256(path) == entry[1]


def same_codec_checkpoint(identity: dict, recorded_sha256: str) -> bool:
    """``same_weights`` for a codec that is already loaded, from its identity record (``checkpoint_sha256`` and
    ``state_dict_sha256`` of the file it read)."""
    if identity.get('checkpoint_sha256') == recorded_sha256:
        return True
    entry = PUBLISHED.get(recorded_sha256)
    return entry is not None and identity.get('state_dict_sha256') == entry[1]
