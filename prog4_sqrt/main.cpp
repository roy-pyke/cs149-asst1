#include <stdio.h>
#include <algorithm>
#include <pthread.h>
#include <math.h>

#include "CycleTimer.h"
#include "sqrt_ispc.h"

using namespace ispc;

extern void sqrtSerial(int N, float startGuess, float* values, float* output);
extern void sqrtNeon(int N, float startGuess, float* values, float* output);
extern void sqrtNeonWithTasks(int N,
                              float startGuess,
                              float* values,
                              float* output,
                              int taskCount);

static void verifyResult(int N, float* result, float* gold) {
    for (int i=0; i<N; i++) {
        if (fabs(result[i] - gold[i]) > 1e-4) {
            printf("Error: [%d] Got %f expected %f\n", i, result[i], gold[i]);
        }
    }
}

int main() {

    const unsigned int N = 20 * 1000 * 1000;
    const float initialGuess = 1.0f;

    float* values = new float[N];
    float* output = new float[N];
    float* gold = new float[N];

    for (unsigned int i=0; i<N; i++)
    {
        // TODO: CS149 students.  Attempt to change the values in the
        // array here to meet the instructions in the handout: we want
        // to you generate best and worse-case speedups
        
        values[i] = 1;
    }

    // generate a gold version to check results
    for (unsigned int i=0; i<N; i++)
        gold[i] = sqrt(values[i]);

    //
    // And run the serial implementation 3 times, again reporting the
    // minimum time.
    //
    double minSerial = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        sqrtSerial(N, initialGuess, values, output);
        double endTime = CycleTimer::currentSeconds();
        minSerial = std::min(minSerial, endTime - startTime);
    }

    printf("[sqrt serial]:\t\t[%.3f] ms\n", minSerial * 1000);

    verifyResult(N, output, gold);

    //
    // Compute the image using the ispc implementation; report the minimum
    // time of three runs.
    //
    double minISPC = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        sqrt_ispc(N, initialGuess, values, output);
        double endTime = CycleTimer::currentSeconds();
        minISPC = std::min(minISPC, endTime - startTime);
    }

    printf("[sqrt ispc]:\t\t[%.3f] ms\n", minISPC * 1000);

    verifyResult(N, output, gold);

    double minNeon = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        sqrtNeon(N, initialGuess, values, output);
        double endTime = CycleTimer::currentSeconds();
        minNeon = std::min(minNeon, endTime - startTime);
    }

    printf("[sqrt neon]:\t\t[%.3f] ms\n", minNeon * 1000);

    verifyResult(N, output, gold);

    const int neonTaskCounts[] = {
        2, 4, 5, 6, 8, 12, 16, 32, 64, 96, 128
    };
    double minTaskNeon = 1e30;
    int bestNeonTaskCount = 0;

    for (int taskCount : neonTaskCounts) {
        double minForTaskCount = 1e30;
        for (int run = 0; run < 10; ++run) {
            double startTime = CycleTimer::currentSeconds();
            sqrtNeonWithTasks(
                N, initialGuess, values, output, taskCount);
            double endTime = CycleTimer::currentSeconds();
            minForTaskCount =
                std::min(minForTaskCount, endTime - startTime);
        }

        printf("[sqrt neon %3d tasks]:\t[%.3f] ms\n",
               taskCount,
               minForTaskCount * 1000);

        if (minForTaskCount < minTaskNeon) {
            minTaskNeon = minForTaskCount;
            bestNeonTaskCount = taskCount;
        }
    }

    printf("[sqrt neon best]:\t[%.3f] ms (%d tasks)\n",
           minTaskNeon * 1000,
           bestNeonTaskCount);

    verifyResult(N, output, gold);

    // Clear out the buffer
    for (unsigned int i = 0; i < N; ++i)
        output[i] = 0;

    //
    // Tasking version of the ISPC code
    //
    double minTaskISPC = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        sqrt_ispc_withtasks(N, initialGuess, values, output);
        double endTime = CycleTimer::currentSeconds();
        minTaskISPC = std::min(minTaskISPC, endTime - startTime);
    }

    printf("[sqrt task ispc]:\t[%.3f] ms\n", minTaskISPC * 1000);

    verifyResult(N, output, gold);

    printf("\t\t\t\t(%.2fx speedup from ISPC)\n", minSerial/minISPC);
    printf("\t\t\t\t(%.2fx speedup from NEON)\n", minSerial/minNeon);
    printf("\t\t\t\t(%.2fx speedup from NEON with %d tasks)\n",
           minSerial/minTaskNeon,
           bestNeonTaskCount);
    printf("\t\t\t\t(%.2fx speedup from task ISPC)\n", minSerial/minTaskISPC);

    delete [] values;
    delete [] output;
    delete [] gold;

    return 0;
}
