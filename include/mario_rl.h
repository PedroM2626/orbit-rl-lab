#ifndef MARIO_RL_H
#define MARIO_RL_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Handle is exclusive: do not access it concurrently. All buffers must be
 * contiguous, naturally aligned and non-overlapping. Counts refer to num_envs passed to create.
 * Status: 0 = success, -1 = error; errors are local to the calling thread. */
void *mrl_create(const char *path, const char *variant, size_t num_envs, uint64_t seed);
/* Explicit base character, validated against the level's game profile. */
void *mrl_create_character(const char *path, const char *variant, size_t num_envs, uint64_t seed, uint32_t character);
void mrl_destroy(void *handle);
/* Immutable exact episode checkpoint from this library/build, transferable to
 * an identical level and variant in another batch. NULL mask broadcasts to all.
 * Destroy each snapshot once, even after destroying the source batch. */
void *mrl_snapshot(const void *handle, size_t index);
void mrl_snapshot_destroy(void *snapshot);
int mrl_restore(void *handle, const void *snapshot, const uint8_t *mask, float *observations);
/* For a copy that follows a running game: puts environment `index` at pose[9] = position, velocity
 * and up (metres) and keeps its mechanisms' clock. An ended episode goes on. observations: 64 floats. */
int mrl_follow(void *handle, size_t index, const float *pose, int grounded, float *observations);
/* Sets the motion clock (seconds) of the mesh with id `mesh`, for a mechanism that the running game
 * started at another time. The next step or mrl_follow shows it. */
int mrl_set_mesh_clock(void *handle, size_t index, const char *mesh, float seconds);
/* Live reload (level editors): moves environment `index` of a snapshot taken from an
 * EARLIER version of the level into this batch, which was built from the edited level.
 * Position, velocity, clock, score and each per-object table whose object count is
 * unchanged carry over; the rest keeps its fresh-episode value. Level/variant need
 * not match (unlike mrl_restore). obs receives num_envs*64 floats. */
int mrl_adopt(void *handle, size_t index, const void *snapshot, float *observations);
/* Output is uint8 [num_envs,height,width,channels], channels = 1 or 3. */
int mrl_render(const void *handle, size_t width, size_t height, size_t channels,
               float fov_degrees, float distance, float lift, float far_plane, uint8_t *out);
/* Per environment: counts[1], triangles[capacity,3,3], colors[capacity,3].
 * Status 2 means capacity was insufficient. counts holds the required sizes. */
int mrl_scene(const void *handle, size_t width, size_t height, float fov_degrees,
              float distance, float lift, float far_plane, size_t capacity,
              uint32_t *counts, float *triangles, float *colors);
/* Camera-space triangles [N,3,3], lit RGB [N,3], uint8 RGB output [H,W,3]. */
int mrl_rasterize(const float *triangles, const float *colors, size_t count,
                  size_t width, size_t height, float focal, float far_plane, uint8_t *rgb);
/* Static UTF-8 target triple. Open-loop recordings are qualified by this target. */
const char *mrl_build_target(void);
size_t mrl_obs_dim(void);
size_t mrl_avatar_dim(void);
/* Additional character/form/timer features [num_envs,32]; legacy observations stay unchanged. */
int mrl_avatar_features(const void *handle, float *out);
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
/* One decision of up to repeat controls: first[num_envs*width] on the first, held on
 * the rest, rewards summed until the episode ends and one final observation. width is
 * 5 or 8. Nonzero ground_crouch ignores crouch off the ground. */
int mrl_step_repeat(void *handle, const float *first, const float *held,
                    size_t width, uint32_t repeat, uint8_t ground_crouch,
                    float *observations, float *rewards, uint8_t *terminated,
                    uint8_t *truncated);
/* As mrl_raycast, for directions[count*3] in each environment's own right/up/facing
 * frame, cast from its position; out[num_envs,count]. */
int mrl_body_raycast(const void *handle, const float *directions, size_t count,
                     float range, float *out);
/* Optional normalized mechanics features (12 per environment), without JSON. */
size_t mrl_features_dim(void);
int mrl_state_features(const void *handle, float *features);
/* Read-only geometric ray distances in metres. rays[num_envs,count,6] contains
 * world origin xyz + direction xyz (normalized internally); out[num_envs,count].
 * Miss = range; containing box/sphere = 0. count 1..1024, range (0,10000],
 * total rays <= 4194304. Geometry ignores player-specific pass-through flags;
 * non-solid water, enemies, collectibles and damage volumes are excluded.
 * Caller supplies valid float-aligned buffers of the stated sizes; input/output
 * must not overlap. Python additionally checks its output buffer for aliasing. */
int mrl_raycast(const void *handle, const float *rays, size_t count, float range, float *out);
/* Active moving meshes, in source-array order. indices[count] identifies each
 * mesh in the level document; poses[num_envs,count,7] is position + xyzw rotation.
 * pose_count is the number of output floats, NOT the number of meshes. */
size_t mrl_motion_count(const void *handle);
int mrl_motion_indices(const void *handle, uint32_t *indices, size_t count);
int mrl_motion_poses(const void *handle, float *poses, size_t pose_count);
/* Evaluate local gravity using an episode's current signals/follower offsets.
 * positions[count,3] and gravity[count,3] must not alias. count <= 1,000,000. */
int mrl_sample_gravity(const void *handle, size_t index, const float *positions,
                       size_t count, float *gravity);
/* Query with out=NULL, capacity=0; result includes trailing NUL. Writes only
 * if capacity is sufficient; returns 0 on error. Not a training-path API. */
size_t mrl_state_json(void *handle, size_t index, char *out, size_t capacity);
/* Same capacity contract. Current character/form parameters and body radius;
 * profile-specific integrator overrides still apply. Offline inspection only. */
size_t mrl_physics_parameters_json(const void *handle, size_t index, char *out, size_t capacity);
/* Saved secondary-nozzle entry state. Character IDs 0..3 or UINT32_MAX for
 * the level default; nozzle IDs hover=0, rocket=1, turbo=2. Requires FLUDD. */
void *mrl_create_loadout(const char *path, const char *variant, size_t count,
                         uint64_t seed, uint32_t character, uint32_t secondary_nozzle);
#ifdef __cplusplus
}
#endif
#endif
