"""UBody+PEAR evaluation-only loader (subclass of SMPLFX_BASE)."""
import os.path as osp
import re
import glob

from data.datasets.SMPLFX_BASE import SMPLFX_BASE


class UBODY_SMPLFX(SMPLFX_BASE):
    DEFAULT_DIRNAME = 'UBody'
    PRETTY_NAME     = 'UBody PEAR dataset:'
    # FLAT_HAND_MEAN inherited as False (matches OSX human_models.py default)

    def _build_json_map(self):
        """parent_name (Scene_Sxx) -> [(json_path, image_prefix), ...]."""
        pear_optim_dir = osp.join(self.data_root, 'annot')
        json_files = glob.glob(osp.join(pear_optim_dir, '**', '*.json'), recursive=True)
        json_map = {}
        for jp in json_files:
            scene_name = osp.splitext(osp.basename(jp))[0]
            m = re.match(r'(.+_S\d+)', scene_name)
            parent_name = m.group(1) if m else scene_name
            rel = osp.relpath(osp.dirname(jp), pear_optim_dir).replace('\\', '/')
            json_map.setdefault(parent_name, []).append((jp, rel))
        return json_map