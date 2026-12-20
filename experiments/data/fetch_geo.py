#!/usr/bin/env python3
"""Download GEO supplementary files and check them (standard library only).

What and why: the paper reads several public GEO data sets as their authors deposited them; GEO publishes no checksums,
so every file of a preset is checked against the size and SHA-256 of the copy the study read, and a file with other
content is not put in place (fetching.fetch).  An interrupted download resumes from its .part file; a file already
present with the recorded digest is not downloaded again.  sha256.txt, fetch.log and FETCH_DONE are written in each
target folder.

  python -m experiments.data.fetch_geo <preset> [<preset> ...]
      emt         EMT time course, A549 + TGFB1 (Cook and Vanderhyden 2020; GSE147405)
      renge       RENGE, human iPSC scCRISPR screen, days 2-5 (Ishikawa et al. 2023; GSE213069)
                  both into the further time courses' raw folders, $SUPPDS_WORK/data/<preset>/raw/
                  (default <work>/further_time_courses/data/<preset>/raw/)
      larry       LARRY in vitro (Weinreb et al. 2020; GSM4185642 of GSE140802), the six files that
                  experiments/states/technical_duplicates.py and the fate modules read, into
                  paths.data('external/larry_geo')
      notch1      NOTCH1 cardiac differentiation, wild type and knockout (GSE196632)
      aissa       PC9 under erlotinib, six Drop-seq files, one per day (Aissa et al. 2021; GSE134839)
      watermelon  PC9 under osimertinib (Oren et al. 2021; GSE150949)
      veres       Veres et al. 2019 stage-5 processed counts (GSE114412), stored without the series prefix as
                  Stage_5.all.processed_counts.tsv.gz
                  these four into <work>/downloads/<folder>/, where experiments/forecasting/further_time_courses.py
                  reads them (RAW / 'notch1', RAW / 'aissa_gse134839', OREN, VERES_RAW)
      celltag_multi  CellTag-multi reprogramming of fibroblasts to induced endoderm progenitors (Jindal et al. 2024;
                  SuperSeries GSE216521): the 21 RNA libraries of days 3, 12 and 21 (GSM6675617-GSM6675637) and the
                  authors' clone table, which GEO does not hold, from github.com/morris-lab/CellTag-multi-2023
                  (clone_tables/, commit ba882401)
                  into <work>/downloads/<folder>/, where the build stage of
                  experiments/fate/second_lineage_systems.py reads it (CELLTAG; it reads the watermelon
                  folder as WATERMELON); experiments/data/fetch_second_lineage_systems.py runs the build
  python -m experiments.data.fetch_geo all
      every preset
  python -m experiments.data.fetch_geo <dataset> <series directory URL> <file> [<file> ...]
      other files into $SUPPDS_WORK/data/<dataset>/raw/; without a recorded digest they are only downloaded and their
      sha256 recorded (a file already present is kept)

GEO records carry no data licence; the submitters' data are public under the NCBI GEO terms.  Cite each data set's
paper.  These files are not redistributed with this repository.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

from experiments.common import paths
from experiments.data.fetching import Log, download, fetch, write_sha256_list

W = Path(os.environ.get('SUPPDS_WORK', str(paths.work('further_time_courses'))))
GEO = 'https://ftp.ncbi.nlm.nih.gov/geo'


def geo(accession, name):
    """URL of a supplementary file of a GEO series (GSE...) or sample (GSM...)."""
    kind = 'series' if accession.startswith('GSE') else 'samples'
    return f'{GEO}/{kind}/{accession[:-3]}nnn/{accession}/suppl/{name}'


LARRY = 'GSM4185642_stateFate_inVitro_'
# the CellTag-multi clone table (clone and cell type of every barcoded cell): not deposited at GEO; the authors'
# repository at the commit that added it (the file is unchanged on the default branch)
CELLTAG_MULTI_TABLE = 'b4.rna&atac.r1&2_master_rev1_annotated.csv'
CELLTAG_MULTI_TABLE_URL = ('https://raw.githubusercontent.com/morris-lab/CellTag-multi-2023/'
                           'ba88240170931150e8a67c979967ffddb31d0ffc/clone_tables/'
                           'b4.rna%26atac.r1%262_master_rev1_annotated.csv')
# CellTag-multi RNA libraries of days 3, 12 and 21: (GEO sample, day and library, size, SHA-256)
CELLTAG_MULTI_RNA = (
    ('GSM6675617', '3-RNA-r1-1', 63_457_253, 'a126734cab94f5de3ee26fc3caaf913159278ca155e2e4fab77a1f222b006473'),
    ('GSM6675618', '3-RNA-r1-2', 60_603_314, 'cbafb0a2f4ce7f7869df9d7f35cd52205bdad80b88baac7ead4ca1fabe86321a'),
    ('GSM6675619', '3-RNA-r1-3', 66_935_597, 'b7ae7289e2350ed2bc65262e7acc86c8da1803a0b78253f61bf7df36dc6c10a2'),
    ('GSM6675620', '3-RNA-r1-4', 64_600_362, '71deb82099a7bbd346c8df5c4494ab988f6d69a6cc31ab18d46e6ef7f6c5f196'),
    ('GSM6675621', '3-RNA-r2-1', 53_739_078, '8cee1b6707c8fd3f30adf1a305c9146389d5f64464c3abb15fbff4150a09b735'),
    ('GSM6675622', '3-RNA-r2-2', 72_833_546, '169e60a61d6f27174748eccbd8a1daa7f0faa1808333432838aed7722d9aef45'),
    ('GSM6675623', '3-RNA-r2-3', 60_114_517, 'b972b111c429a7a52deb371416a4457d88faf9febe74e15f77f358a4d64e9a9a'),
    ('GSM6675624', '3-RNA-r2-4', 53_334_971, 'fb567777f99818e4aef0c226f3b648fb1b543cb338ddc9ceb1d8ce66d4703400'),
    ('GSM6675625', '3-RNA-r2-5', 50_165_409, 'cb761bb9af5e0a9b466bfc73e1a04ba8b975a1f642fa0b33b56ee6cab61156e4'),
    ('GSM6675626', '12-RNA-r1-1', 12_759_724, '50c67a1ffbc3706528c59871e30de7582806ee59173dee894a0ab946074e70e5'),
    ('GSM6675627', '12-RNA-r1-2', 14_469_854, '25065b506eec68df67e096982c383a7d6a470ed4bc4616879ece3db7b69db051'),
    ('GSM6675628', '12-RNA-r2-1', 22_940_576, '0f0b99817d9a69ea29ce5f3936788344c7f77059b46d9201961e08b69d81fa4e'),
    ('GSM6675629', '12-RNA-r2-2', 17_935_490, '5281aeb008c8e01e7a9d3263517e917b39537c8a009416fe039af80c78884753'),
    ('GSM6675630', '21-RNA-r1-1', 45_692_147, 'd3f1d7fa4fa0e5f507b6fefa81cdaa9ce295978bd2f974d46cfc604ffc64e83e'),
    ('GSM6675631', '21-RNA-r1-2', 48_321_071, 'b0b3016ac178a222106cdd8ce418be523c2aadab404d60e854cbf3fea887e4b8'),
    ('GSM6675632', '21-RNA-r1-3', 47_784_722, 'fbd62c825c7450a8df8e472e218158ac92cc92e57855b59d490d79e6d07f0889'),
    ('GSM6675633', '21-RNA-r1-4', 39_542_607, 'e2e5b113caba00d06c02a7bc0352daf693309bf58a80ee5a07aa473c25563535'),
    ('GSM6675634', '21-RNA-r2-1', 51_289_176, '51d849bf16e67b7615421604a72f2630e210d485c89d83c16b8c5283b8259363'),
    ('GSM6675635', '21-RNA-r2-2', 73_447_061, '7c67dfb1b887ae4c8eb2f27a8bfb6821baf5127c57eefd8a7e3ee33b8f92d600'),
    ('GSM6675636', '21-RNA-r2-3', 49_713_600, '938d665d1b9abe9bdc9dff5561ab30f306661dd81d4d6d526e3ed1497a5ded08'),
    ('GSM6675637', '21-RNA-r2-4', 56_781_534, '8474466a32cae126c5a026d2d01a94aad98dfcb389debb6ffaac231d784f92e4'),
)
# preset -> (target folder, [(URL, local name or None for the URL's, size, SHA-256 of the copy the study used)])
PRESETS = {
    'emt': (lambda: W / 'data' / 'emt' / 'raw', [
        (geo('GSE147405', 'GSE147405_A549_TGFB1_TimeCourse_UMI_matrix.csv.gz'), None, 10_848_345,
         '8c8d8bc4480b6e12b8e7982bf71e43ff7cb0b1158f48dfe6932af84f9aab9a31'),
        (geo('GSE147405', 'GSE147405_A549_TGFB1_TimeCourse_metadata.csv.gz'), None, 187_064,
         'e253a4fd1ee5b6479a719419b22f156638a633eb2992f9ba0290c6a3163e3100')]),
    'renge': (lambda: W / 'data' / 'renge' / 'raw', [
        (geo('GSE213069', 'GSE213069_day2.tar.gz'), None, 73_980_930,
         'ba0f047c87ddd97a2a8c8226146b3eed7854a4f94973ed74211b534b31262292'),
        (geo('GSE213069', 'GSE213069_day3.tar.gz'), None, 92_896_822,
         'd777cfce826c85a48c7d8d48356dd7e9db8e1588789906740b4408cf0315615b'),
        (geo('GSE213069', 'GSE213069_day4.tar.gz'), None, 106_844_073,
         '52df5fb3b748f95c35cf3629e4bc3c6097c136641099f8d89dcf4d5a214d58ec'),
        (geo('GSE213069', 'GSE213069_day5.tar.gz'), None, 102_020_882,
         '779db9f64ed5f16b4da010d25e9ab54eed44186a64b10c7d9b5d75045e9dc34f'),
        (geo('GSE213069', 'GSE213069_gRNA_name_list.xlsx'), None, 9_579,
         '8d090c7dabe336f2aab5ad0f43a035dff725db25e45f98205d4a052d394da466')]),
    'larry': (lambda: paths.data('external', 'larry_geo'), [
        (geo('GSM4185642', LARRY + 'metadata.txt.gz'), None, 2_215_288,
         'd98f67d01aa5d9aa3f8000466d6bf19bdb0596ecdc3eb7ef896b6f6ff49b55a2'),
        (geo('GSM4185642', LARRY + 'cell_barcodes.txt.gz'), None, 595_644,
         'ec5396aaf38526f43d4d1b67997e2ef88cc9c227bd76d92250ca0077ae25d49f'),
        (geo('GSM4185642', LARRY + 'library_names.txt.gz'), None, 2_586,
         '6237a8527854a514ee6ed8188ba97d8d9f25bb83af8fa0297942019e35129801'),
        (geo('GSM4185642', LARRY + 'gene_names.txt.gz'), None, 66_130,
         '0e4513b828461b9ea1c48740a14686d417f06ff0137c4ae61a780a2c4ae0303d'),
        (geo('GSM4185642', LARRY + 'clone_matrix.mtx.gz'), None, 197_607,
         '3ec9c54e9b1b53697f2a247609014c903e6670cc28a5cf0d8016810a101a7148'),
        (geo('GSM4185642', LARRY + 'normed_counts.mtx.gz'), None, 2_065_697_092,
         'f0736087e71f039baaa3d735f6fde87f391eb8df89c6a8223593e37ab48e2564')]),
    'notch1': (lambda: paths.work('downloads', 'notch1'), [
        (geo('GSE196632', 'GSE196632_counts.csv.gz'), None, 778_401_058,
         'e91acf17684ecc3dcc104c1860892f5e5b12f57de6c521c5a623a4366f9849ef'),
        (geo('GSE196632', 'GSE196632_metadata.csv.gz'), None, 1_277_780,
         'ab7742223fbb3632f1f69a854655743e66fde8025f57807ed6a095eec9db14b0')]),
    'aissa': (lambda: paths.work('downloads', 'aissa_gse134839'), [
        (geo(gsm, f'{gsm}_D{day}.dge.txt.gz'), None, size, sha) for gsm, day, size, sha in (
            ('GSM3972657', 0, 2_809_809, '28a5ee74ced558f8b4505ba9b4b817aae8874f2995cb82e40fa9929722991518'),
            ('GSM3972658', 1, 847_346, '3a403b03003fc0928dd888a791591cae8f75e5453c040fa6a1fa95bb763501b2'),
            ('GSM3972659', 2, 838_014, 'bbd7cdcbdc333e1c65eb4ce9e6f526888714ba98168f1285b0f11413207ff69a'),
            ('GSM3972660', 4, 777_431, '83630311f66836099da4313ad0bb69cc3a16b1eff8cb2785e09a93922f86c3a7'),
            ('GSM3972661', 9, 1_060_950, 'f3419c1bcd6b48e479afc88578331694282ededab29f2e2e02ea1508a0b880a9'),
            ('GSM3972662', 11, 929_035, '132613113237c4ca9497af0c9ad25a2ac2b706f71cdd279cf2b631c11b91753d'))]),
    'watermelon': (lambda: paths.work('downloads', 'watermelon'), [
        (geo('GSE150949', 'GSE150949_metaData_with_lineage.txt.gz'), None, 1_759_405,
         '91da44b34714a1bcbb7f37b92aa371d55e53b09df42be7c89191223ebab6b1f4'),
        (geo('GSE150949', 'GSE150949_pc9_count_matrix.csv.gz'), None, 123_096_563,
         '37b4e957392121d5ab8c8475793415d58dfc881eab5a0eb736773b6b464febce')]),
    'veres': (lambda: paths.work('downloads', 'veres'), [
        (geo('GSE114412', 'GSE114412_Stage_5.all.processed_counts.tsv.gz'), 'Stage_5.all.processed_counts.tsv.gz',
         108_394_226, '9304c5ed767f72af3108e303176c8487737b0ede25965be66e2455b708cfba15')]),
    'celltag_multi': (lambda: paths.work('downloads', 'celltag_multi'), [
        (geo(gsm, f'{gsm}_B4D{library}_filtered_feature_bc_matrix.h5'), None, size, sha)
        for gsm, library, size, sha in CELLTAG_MULTI_RNA] + [
        (CELLTAG_MULTI_TABLE_URL, CELLTAG_MULTI_TABLE, 5_572_281,
         '6d64e578c90f4033771f50132897c5f28c6dc7da73bd249cca000adb345bf0a3')]),
}


def fetch_preset(name):
    dest, files = PRESETS[name]
    d = dest()
    log = Log(d)
    log(f'{name}: {len(files)} files')
    targets = []
    for url, local, size, sha in files:
        target = d / (local or url.rsplit('/', 1)[1])
        fetch(url, target, sha, log, size=size)
        targets.append(target)
    write_sha256_list(d, targets)
    (d / 'FETCH_DONE').touch()
    log(f'{name}: done, every file equal to the copy the study used')


def fetch_unrecorded(dataset, url, files):
    """Files without a recorded digest: downloaded (resumed from .part), sha256 recorded, present files kept."""
    d = W / 'data' / dataset / 'raw'
    log = Log(d)
    targets = []
    for name in files:
        target = d / name
        if target.is_file():
            log(f'{name}: present, kept (no recorded digest to compare with)')
        else:
            part = d / f'{name}.part'
            download(f'{url}/{name}', part, log)
            part.replace(target)
            log(f'{name}: {target.stat().st_size} bytes')
        targets.append(target)
    write_sha256_list(d, targets)
    (d / 'FETCH_DONE').touch()
    log('done (sha256 recorded, not compared)')


def main(argv):
    if argv and all(a in PRESETS or a == 'all' for a in argv):
        for name in dict.fromkeys(PRESETS if 'all' in argv else argv):
            fetch_preset(name)
    elif len(argv) >= 3 and argv[0] not in PRESETS:
        fetch_unrecorded(argv[0], argv[1].rstrip('/'), argv[2:])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
