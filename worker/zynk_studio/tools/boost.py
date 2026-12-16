"""Boost — 2× upscale (Proteus 4 / Iris 3) and frame interpolation (Apollo 8 / Chronos 2) in one job.

Frames are interpolated at the source size first (the cheaper order on a T4, especially for Chronos and full-detail
2×), then every output frame — original and synthesized — goes through the Proteus/Iris upscaler with its temporal
state, and the final writer scales the 2× result to the source's 2× output size. Slow motion stretches the sound
the same way Motion does."""
from ..jobs import JobError
from ..media import read_frames
from ..settings import MAX_FPS, out_frame_count, proteus_input_cap, resolve_fps
from .common import Cancelled, _writer, read_step, run_tool, save_step
from .motion import ApolloInterpolator, ChronosInterpolator, FrameStore
from .onnx_common import sessions
from .proteus import ProteusUpscaler, _params


def run_boost(job, progress, nets):
    s = job.settings

    def body(ws):
        info = read_step(job, progress)
        if info.image:
            raise JobError('Boost works on videos.')
        target = resolve_fps(s.fps, info.fps)
        out_fps = min(target or info.fps, MAX_FPS)
        slowmo = int(s.slowmo or 1)
        rate = out_fps * slowmo
        n_src = max(1, int(info.frames or 1))
        n_out = out_frame_count(n_src, info.fps, out_fps, slowmo)

        up_title = 'Proteus 4' if s.up_model == 'proteus' else 'Iris 3'
        mo_title = 'Apollo 8' if s.motion_model == 'apollo' else 'Chronos 2'
        progress.busy(f'Preparing the {up_title} and {mo_title} models…')
        up_sess = sessions(nets.cache, s.up_model, progress)
        mo_sess = sessions(nets.cache, s.motion_model, progress)
        progress.busy('')
        for title, sess in ((up_title, up_sess), (mo_title, mo_sess)):
            provider = ', '.join(sess[0].get_providers()) if sess else 'none'
            progress.note(f'{title} loaded on {provider} · {len(sess)} ONNX sessions')
        upscaler = ProteusUpscaler(up_sess, _params(s))

        final = (info.w * 2, info.h * 2)
        read_size = None
        cap = proteus_input_cap(getattr(s, 'speed', 'fast'))
        if cap and min(info.w, info.h) > cap:
            f = cap / min(info.w, info.h)
            read_size = (max(2, round(info.w * f) // 2 * 2), max(2, round(info.h * f) // 2 * 2))
            progress.note(f'Prepared at {min(read_size)}p for speed, then enlarged to {min(final)}p. '
                          'Pick Quality for full-detail 2×.')

        current = {'k': 0}

        def on_tile(done, total):
            progress.busy(f'{mo_title} · frame {current["k"] + 1}/{n_out} · tile {done}/{total}')

        engine = ApolloInterpolator(mo_sess, on_tile) if s.motion_model == 'apollo' else ChronosInterpolator(mo_sess, on_tile)

        plan: list = []
        need: dict = {}
        for k in range(n_out):
            pos = round(k * info.fps / rate, 6)
            idx = int(pos)
            t = pos - idx
            if t < 1e-3 or idx >= n_src - 1:
                plan.append((min(idx, n_src - 1), 0.0))
                continue
            t_key = round(t, 4)
            plan.append((idx, t_key))
            need.setdefault(idx, set()).add(t_key)

        progress.step('Boosting', n_out)
        source = read_frames(job.input, info)
        store = FrameStore(source)
        cur_idx = None
        cur_map: dict = {}
        writer = None
        try:
            for k, (idx, t) in enumerate(plan):
                current['k'] = k
                if progress.cancelled:
                    raise Cancelled()
                if t == 0.0:
                    src_frame = store.get(idx)
                    if src_frame is None:
                        raise JobError('This video has no frames.')
                else:
                    if idx != cur_idx:
                        store.drop_before(idx - 1 if s.motion_model == 'apollo' else idx)
                        ts = sorted(need.get(idx, ()))
                        progress.busy(f'{mo_title} · frame {k + 1}/{n_out}')
                        if s.motion_model == 'apollo':
                            window = [store.get(idx + d) for d in (-1, 0, 1, 2)]
                            if any(fr is None for fr in window):
                                raise JobError('This video has no frames.')
                            cur_map = engine.interp_blocks(window, ts)
                        else:
                            f0 = store.get(idx)
                            f1 = store.get(idx + 1)
                            if f0 is None or f1 is None:
                                raise JobError('This video has no frames.')
                            cur_map = {tt: engine.interp(f0, f1, tt) for tt in ts}
                        cur_idx = idx
                    src_frame = cur_map.get(t)
                    if src_frame is None:
                        src_frame = store.get(idx)
                progress.busy(f'{up_title} · frame {k + 1}/{n_out}')
                up = upscaler(src_frame, lambda: progress.cancelled)
                if writer is None:
                    uh, uw = up.shape[:2]
                    writer = _writer(ws.tmp(), uw, uh, out_fps, progress, last=True, export=s.export, out_size=final)
                writer.write(up)
                progress.tick()
            if writer is None:
                raise JobError('This video has no frames.')
            writer.close()
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        finally:
            try:
                source.close()
            except Exception:
                pass
        return save_step(ws, writer.path, job, progress, s.export, stretch=slowmo if slowmo > 1 else 1.0)

    return run_tool(job, progress, body)
