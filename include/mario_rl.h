#ifndef MARIO_RL_H
#define MARIO_RL_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Handle is exclusive: do not access it concurrently. All buffers must be
 * contiguous and non-overlapping. Counts refer to num_envs passed to create.
 * Status: 0 = success, -1 = error; errors are local to the calling thread. */
void *mrl_create(const char *path, const char *variant, size_t num_envs, uint64_t seed);
void mrl_destroy(void *handle);
/* Immutable exact episode checkpoint from this library/build, transferable to
 * an identical level and variant in another batch. NULL mask broadcasts to all.
 * Destroy each snapshot once, even after destroying the source batch. */
void *mrl_snapshot(const void *handle, size_t index);
void mrl_snapshot_destroy(void *snapshot);
int mrl_restore(void *handle, const void *snapshot, const uint8_t *mask, float *observations);
/* Camera-space triangles [N,3,3], lit RGB [N,3], uint8 RGB output [H,W,3]. */
int mrl_rasterize(const float *triangles, const float *colors, size_t count,
                  size_t width, size_t height, float focal, float far_plane, uint8_t *rgb);
size_t mrl_obs_dim(void);
size_t mrl_action_dim(void);
const char *mrl_last_error(void);
int mrl_reset(void *handle, uint64_t seed, float *observations);
int mrl_reset_done(void *handle, const uint8_t *mask, uint64_t seed, float *observations);
int mrl_step(void *handle, const float *actions, float *observations,
             float *rewards, uint8_t *terminated, uint8_t *truncated);
/* Optional extended ABI: num_envs * 8 floats, ordered as
 * move_x, move_z, jump, crouch, spin/spray, dive, nozzle_switch, spray_pitch.
 * The original five-action ABI and mrl_action_dim remain unchanged. */
int mrl_step_extended(void *handle, const float *actions, float *observations,
                      float *rewards, uint8_t *terminated, uint8_t *truncated);
/* Optional normalized mechanics features (12 per environment), without JSON. */
size_t mrl_features_dim(void);
int mrl_state_features(const void *handle, float *features);
/* Query with out=NULL, capacity=0; result includes trailing NUL. Writes only
 * if capacity is sufficient; returns 0 on error. Not a training-path API. */
size_t mrl_state_json(void *handle, size_t index, char *out, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
