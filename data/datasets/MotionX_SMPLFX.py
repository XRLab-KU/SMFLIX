"""Motion-X+PEAR evaluation-only loader (subclass of SMPLFX_BASE)."""
import os.path as osp
import glob

from data.datasets.SMPLFX_BASE import SMPLFX_BASE


class MotionX_SMPLFX(SMPLFX_BASE):
    DEFAULT_DIRNAME = 'Motion-X++'
    PRETTY_NAME     = 'Motion-X++ PEAR dataset:'
    FLAT_HAND_MEAN  = True   # Motion-X official renderer uses flat_hand_mean=True

    def _build_json_map(self):
        """split entry "<category>/<clip>" -> [(annot/<category>/<clip>.json, <category>)]."""
        pear_optim_dir = osp.join(self.data_root, 'annot')
        json_files = glob.glob(osp.join(pear_optim_dir, '**', '*.json'), recursive=True)
        json_map = {}
        for jp in json_files:
            rel_dir = osp.relpath(osp.dirname(jp), pear_optim_dir).replace('\\', '/')
            stem = osp.splitext(osp.basename(jp))[0]
            key = stem if rel_dir == '.' else f'{rel_dir}/{stem}'
            image_prefix = '.' if rel_dir == '.' else rel_dir
            json_map.setdefault(key, []).append((jp, image_prefix))
        return json_map