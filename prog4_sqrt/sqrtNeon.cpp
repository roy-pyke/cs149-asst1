#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>

static inline uint32x4_t activeLanes(float32x4_t x,
                                     float32x4_t guess,
                                     float32x4_t one,
                                     float32x4_t threshold) {
    float32x4_t guessSquared = vmulq_f32(guess, guess);
    float32x4_t error = vabdq_f32(vmulq_f32(guessSquared, x), one);
    return vcgtq_f32(error, threshold);
}

static inline float32x4_t nextGuess(float32x4_t x,
                                    float32x4_t guess,
                                    float32x4_t three,
                                    float32x4_t half) {
    float32x4_t guessSquared = vmulq_f32(guess, guess);
    float32x4_t guessCubed = vmulq_f32(guessSquared, guess);
    float32x4_t numerator =
        vfmsq_f32(vmulq_f32(three, guess), x, guessCubed);
    return vmulq_f32(numerator, half);
}

void sqrtNeon(int N,
              float initialGuess,
              float values[],
              float output[]) {
    const float kThreshold = 0.00001f;
    const float32x4_t one = vdupq_n_f32(1.f);
    const float32x4_t three = vdupq_n_f32(3.f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t initial = vdupq_n_f32(initialGuess);
    const float32x4_t threshold = vdupq_n_f32(kThreshold);

    int i = 0;
    for (; i + 7 < N; i += 8) {
        float32x4_t x0 = vld1q_f32(values + i);
        float32x4_t x1 = vld1q_f32(values + i + 4);
        float32x4_t guess0 = initial;
        float32x4_t guess1 = initial;
        uint32x4_t active0 = activeLanes(x0, guess0, one, threshold);
        uint32x4_t active1 = activeLanes(x1, guess1, one, threshold);

        while (vmaxvq_u32(vorrq_u32(active0, active1)) != 0) {
            float32x4_t candidate0 = nextGuess(x0, guess0, three, half);
            float32x4_t candidate1 = nextGuess(x1, guess1, three, half);

            guess0 = vbslq_f32(active0, candidate0, guess0);
            guess1 = vbslq_f32(active1, candidate1, guess1);

            active0 = vandq_u32(
                active0, activeLanes(x0, guess0, one, threshold));
            active1 = vandq_u32(
                active1, activeLanes(x1, guess1, one, threshold));
        }

        vst1q_f32(output + i, vmulq_f32(x0, guess0));
        vst1q_f32(output + i + 4, vmulq_f32(x1, guess1));
    }

    for (; i < N; ++i) {
        float x = values[i];
        float guess = initialGuess;
        float error = fabsf(guess * guess * x - 1.f);

        while (error > kThreshold) {
            guess = (3.f * guess - x * guess * guess * guess) * 0.5f;
            error = fabsf(guess * guess * x - 1.f);
        }

        output[i] = x * guess;
    }
}

struct NeonTaskContext {
    int N;
    int taskCount;
    float initialGuess;
    float* values;
    float* output;
};

static void runNeonTask(void* rawContext, size_t taskIndex) {
    NeonTaskContext* context = static_cast<NeonTaskContext*>(rawContext);
    const int vectorsPerTask =
        (context->N + context->taskCount * 8 - 1) / (context->taskCount * 8);
    const int elementsPerTask = vectorsPerTask * 8;
    const int start = static_cast<int>(taskIndex) * elementsPerTask;
    const int end = start + elementsPerTask < context->N
                        ? start + elementsPerTask
                        : context->N;

    if (start < end) {
        sqrtNeon(end - start,
                 context->initialGuess,
                 context->values + start,
                 context->output + start);
    }
}

void sqrtNeonWithTasks(int N,
                       float initialGuess,
                       float values[],
                       float output[],
                       int taskCount) {
    if (taskCount <= 1) {
        sqrtNeon(N, initialGuess, values, output);
        return;
    }

    NeonTaskContext context = {
        N, taskCount, initialGuess, values, output
    };
    dispatch_queue_t queue =
        dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
    dispatch_apply_f(taskCount, queue, &context, runNeonTask);
}
