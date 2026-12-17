"""SignAvatar+PEAR evaluation-only loader (subclass of SMPLFX_BASE)."""
import os.path as osp
import glob

from data.datasets.SMPLFX_BASE import SMPLFX_BASE


class SignAvatar_SMPLFX(SMPLFX_BASE):
    DEFAULT_DIRNAME = 'SignAvatar'
    PRETTY_NAME     = 'SignAvatar PEAR dataset:'
    # FLAT_HAND_MEAN inherited as False (matches SignAvatars vis_language2motion.py)

    def _build_json_map(self):
        """split entry "<clip>" -> [(annot/<clip>.json, '.')] (flat layout)."""
        pear_optim_dir = osp.join(self.data_root, 'annot')
        json_files = glob.glob(osp.join(pear_optim_dir, '*.json'))
        json_map = {}
        for jp in json_files:
            stem = osp.splitext(osp.basename(jp))[0]
            json_map.setdefault(stem, []).append((jp, '.'))
        return json_map