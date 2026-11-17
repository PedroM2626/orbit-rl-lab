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
size_t mrl_obs_dim(void);
size_t mrl_action_dim(void);
const char *mrl_last_error(void);
int mrl_reset(void *handle, uint64_t seed, float *observations);
int mrl_reset_done(void *handle, const uint8_t *mask, uint64_t seed, float *observations);
int mrl_step(void *handle, const float *actions, float *observations,
             float *rewards, uint8_t *terminated, uint8_t *truncated);
/* Query with out=NULL, capacity=0; result includes trailing NUL. Writes only
 * if capacity is sufficient; returns 0 on error. Not a training-path API. */
size_t mrl_state_json(void *handle, size_t index, char *out, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
