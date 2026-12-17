"""TalkSHOW+PEAR evaluation-only loader (subclass of SMPLFX_BASE)."""
import os.path as osp
import glob

from data.datasets.SMPLFX_BASE import SMPLFX_BASE


class Talkshow_SMPLFX(SMPLFX_BASE):
    DEFAULT_DIRNAME = 'Talkshow'
    PRETTY_NAME     = 'Talkshow PEAR dataset:'
    # FLAT_HAND_MEAN inherited as False (matches TalkSHOW scripts/demo.py)
    NUM_BETAS       = 300    # Talkshow JSON smplx_shape is 300-d; truncate to first 200 (matches PEAR fitting)

    def _build_json_map(self):
        """split entry "<host>/<video>" -> all segment JSONs under that video dir."""
        pear_optim_dir = osp.join(self.data_root, 'annot')
        json_files = glob.glob(osp.join(pear_optim_dir, '**', '*.json'), recursive=True)
        json_map = {}
        for jp in json_files:
            rel_dir = osp.relpath(osp.dirname(jp), pear_optim_dir).replace('\\', '/')
            json_map.setdefault(rel_dir, []).append((jp, rel_dir))
        return json_map

    def _resolve_image_path(self, image_root, image_prefix, file_name):
        # Talkshow JSON file_name is already a full relative path under images/.
        return osp.join(image_root, file_name)