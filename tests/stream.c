#include <stdlib.h>
#include <stdio.h>

/* sum a 64 MiB float array 4 times: lots of cache misses, known size */

int main(void){ 
    size_t n=16u<<20; // 16.8 million floats

    float *a = malloc(n * sizeof*a); // allocate 64 MiB

    for(size_t i=0; i<n; i++)
        a[i]=1.0f;

    float s=0; 
    for(int r=0; r<4; r++) 
        for(size_t i=0; i<n; i++) 
            s+=a[i]; 
    
    printf("%f\n",s); return 0; 

}