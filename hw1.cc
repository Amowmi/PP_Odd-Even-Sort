#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <stdlib.h>
#include <boost/sort/spreadsort/float_sort.hpp>


inline int findSmallestLarger(float *data, float buf, int data_size) {
    int left = 0, right = data_size - 1, result = -1;
    while (left <= right) {
        int mid = left + (right - left) / 2;  // Calculate mid to avoid overflow
        if (data[mid] > buf) {
            result = mid;  // We found a candidate, but keep looking in the left half
            right = mid - 1;
        } 
        else left = mid + 1;  
    }
    return result;  // If result is -1, no number larger than buf was found
}

inline int findLargestSmaller(float *data, float buf, int data_size) {
    int left = 0, right = data_size - 1, result = -1;
    while (left <= right) {
        int mid = left + (right - left) / 2;  // Calculate mid to avoid overflow
        if (data[mid] < buf) {
            result = mid;  // We found a candidate, but keep looking in the right half
            left = mid + 1;
        } else right = mid - 1; 
    }
    return result;  // If result is -1, no number smaller than buf was found
}

bool merge_small(float *mine, float *neighbor, int mine_n, int neighbor_n, float *tmp) {
    
    if (neighbor_n == 0) return true; 
    if (*(mine + mine_n - 1) <= *neighbor) return true; // If mine is already smaller than neighbor

    float *mine_ptr = mine;            // Pointer to the current position in mine
    float *neighbor_ptr = neighbor;    // Pointer to the current position in neighbor
    float *tmp_ptr = tmp;              // Pointer to the current position in tmp
    int tmp_len = 0;                   // Tracks the number of elements stored in tmp
    int tmp_idx = 0;                   // Tracks the current element in tmp being used

    while (mine_ptr < mine + mine_n) {
        if (neighbor_ptr >= neighbor + neighbor_n) break; // Exit if all elements in neighbor are used
        
        // If no elements in tmp are available for comparison
        if (tmp_idx >= tmp_len) {
            if (*mine_ptr > *neighbor_ptr) {
                // Store current mine value in tmp and replace it with neighbor
                *(tmp_ptr + tmp_len) = *mine_ptr;
                *mine_ptr = *neighbor_ptr;
                ++neighbor_ptr;
                ++tmp_len;
            }
        } else { // Compare elements from tmp and neighbor
            *(tmp_ptr + tmp_len) = *mine_ptr; // Store current mine in tmp
            if (*(tmp + tmp_idx) <= *neighbor_ptr) {
                *mine_ptr = *(tmp + tmp_idx); // Place tmp value into mine
                ++tmp_idx;
            } else {
                *mine_ptr = *neighbor_ptr; // Place neighbor value into mine
                ++neighbor_ptr;
            }
            ++tmp_len;
        }
        ++mine_ptr; // Move to the next element in mine
    }

    // Handle remaining elements in tmp if there are any
    while (mine_ptr < mine + mine_n && tmp_idx < tmp_len) {
        *(tmp_ptr + tmp_len) = *mine_ptr; // Store current mine in tmp
        *mine_ptr = *(tmp + tmp_idx);     // Place tmp value into mine
        ++mine_ptr;
        ++tmp_idx;
        ++tmp_len;
    }

    return false; // Return false to indicate the merge was completed
}

bool merge_large(float *mine, float *neighbor, int mine_n, int neighbor_n, float *tmp) {
    if (neighbor_n == 0) return true;
    if (*mine >= *(neighbor + neighbor_n - 1)) return true; // If mine is already larger than neighbor

    float *mine_ptr = mine + mine_n - 1;        // Pointer to the current position in mine (start from the end)
    float *neighbor_ptr = neighbor + neighbor_n - 1; // Pointer to the current position in neighbor (start from the end)
    float *tmp_ptr = tmp;                       // Pointer to the current position in tmp
    int tmp_len = 0;                            // Tracks the number of elements stored in tmp
    int tmp_idx = 0;                            // Tracks the current element in tmp being used

    // Merge process (from the end of both arrays)
    while (mine_ptr >= mine) {
        if (neighbor_ptr < neighbor) break; // Exit if all elements in neighbor are used

        // If no elements in tmp are available for comparison
        if (tmp_idx >= tmp_len) {
            if (*mine_ptr <= *neighbor_ptr) {
                // Store current mine value in tmp and replace it with neighbor
                *(tmp_ptr + tmp_len) = *mine_ptr;
                *mine_ptr = *neighbor_ptr;
                --neighbor_ptr;
                ++tmp_len;
            }
        } else { // Compare elements from tmp and neighbor
            *(tmp_ptr + tmp_len) = *mine_ptr; // Store current mine in tmp
            if (*(tmp + tmp_idx) > *neighbor_ptr) {
                *mine_ptr = *(tmp + tmp_idx); // Place tmp value into mine
                ++tmp_idx;
            } else {
                *mine_ptr = *neighbor_ptr; // Place neighbor value into mine
                --neighbor_ptr;
            }
            ++tmp_len;
        }
        --mine_ptr; // Move to the previous element in mine
    }

    // Handle remaining elements in tmp if there are any
    while (mine_ptr >= mine && tmp_idx < tmp_len) {
        *(tmp_ptr + tmp_len) = *mine_ptr; // Store current mine in tmp
        *mine_ptr = *(tmp + tmp_idx);     // Place tmp value into mine
        --mine_ptr;
        ++tmp_idx;
        ++tmp_len;
    }

    return false; // Return false to indicate the merge was completed
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int global_n = atoi(argv[1]);  // Number of elements
    char *input_filename = argv[2];
    char *output_filename = argv[3];


    int local_n = global_n / size; 
    int prev_local_n, next_local_n;
    int left_n = global_n % size;
    int data_start;
    if(rank < left_n){
        ++local_n;
        data_start = local_n * rank;
    }
    else{
        data_start = local_n * rank + left_n;
    }

    if(rank == left_n) prev_local_n = local_n + 1;
    else prev_local_n = local_n;

    if(rank == left_n - 1) next_local_n = local_n - 1;
    else next_local_n = local_n;

    MPI_File input_file, output_file;
    
    float *recv = new float[local_n + 4];  // To hold received data
    float *data = new float[local_n + 4];  // Local data
    float *tmp = new float[local_n + 4];  
    float min_max_buf;
    int send_point, send_len, recv_len;
    bool global_sorted = false, even_sorted = true, odd_sorted = true, local_sorted;
    

    // Open input file and read the data
    MPI_File_open(MPI_COMM_WORLD, input_filename, MPI_MODE_RDONLY, MPI_INFO_NULL, &input_file);
    MPI_File_read_at(input_file, sizeof(float) * data_start, data, local_n, MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&input_file);

    boost::sort::spreadsort::float_sort(data, data + local_n);

    // Odd-even sort algorithm
    if(size > global_n) size = global_n;

    
    while (!global_sorted) {
        even_sorted = odd_sorted = true;
        // Even stage
        if (!(rank & 1) && (rank + 1 < size)) {  // Even ranks
            // send its max to odd, odd's max sent into min_max_buf
            MPI_Sendrecv(&data[local_n - 1], 1, MPI_FLOAT, rank + 1, 0,
                         &min_max_buf, 1, MPI_FLOAT, rank + 1, 0, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);

            send_point = findSmallestLarger(data, min_max_buf, local_n);
            send_len = local_n - send_point;
            // send the length to each other
            MPI_Sendrecv(&send_len, 1, MPI_INT, rank + 1, 0,
                         &recv_len, 1, MPI_INT, rank + 1, 0, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);
            // send the data to each other
            MPI_Sendrecv(&data[send_point], send_len, MPI_FLOAT, rank + 1, 0,
                         recv, recv_len, MPI_FLOAT, rank + 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            even_sorted = merge_small(data, recv, local_n, recv_len, tmp);
        } 
        else if ((rank & 1) && (rank < size)) {  // Odd ranks
            // send its max to even, even's min sent into min_max_buf
            MPI_Sendrecv(&data[0], 1, MPI_FLOAT, rank - 1, 0,
                         &min_max_buf, 1, MPI_FLOAT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);

            send_point = 0;
            send_len = findLargestSmaller(data, min_max_buf, local_n) + 1;
            // send the length to each other
            MPI_Sendrecv(&send_len, 1, MPI_INT, rank - 1, 0,
                         &recv_len, 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);
            // send the data to each other
            MPI_Sendrecv(data, send_len, MPI_FLOAT, rank - 1, 0,
                         recv, recv_len, MPI_FLOAT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            even_sorted = merge_large(data, recv, local_n, recv_len, tmp);
        }

        // Odd stage
        if ((rank & 1) && (rank + 1 < size)) {  // Odd ranks
            // send its min to odd, odd's max sent into min_max_buf
            MPI_Sendrecv(&data[local_n - 1], 1, MPI_FLOAT, rank + 1, 1,
                         &min_max_buf, 1, MPI_FLOAT, rank + 1, 1, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);
            send_point = findSmallestLarger(data, min_max_buf, local_n);
            send_len = local_n - send_point;
            // send the length to each other
            MPI_Sendrecv(&send_len, 1, MPI_INT, rank + 1, 1,
                         &recv_len, 1, MPI_INT, rank + 1, 1, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);
            // send the data to each other
            MPI_Sendrecv(&data[send_point], send_len, MPI_FLOAT, rank + 1, 1,
                         recv, recv_len, MPI_FLOAT, rank + 1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            odd_sorted = merge_small(data, recv, local_n, recv_len, tmp);
        } 
        else if (!(rank & 1) && (rank > 0) && (rank < size)) {  // Even ranks with rank > 0
            // send its max to even, even's min sent into min_max_buf
            MPI_Sendrecv(&data[0], 1, MPI_FLOAT, rank - 1, 1,
                         &min_max_buf, 1, MPI_FLOAT, rank - 1, 1, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);
            send_point = 0;
            send_len = findLargestSmaller(data, min_max_buf, local_n) + 1;
            // send the length to each other
            MPI_Sendrecv(&send_len, 1, MPI_INT, rank - 1, 1,
                         &recv_len, 1, MPI_INT, rank - 1, 1, MPI_COMM_WORLD, MPI_STATUSES_IGNORE);
            // send the data to each other
            MPI_Sendrecv(data, send_len, MPI_FLOAT, rank - 1, 1,
                         recv, recv_len, MPI_FLOAT, rank - 1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            odd_sorted = merge_large(data, recv, local_n, recv_len, tmp);
        }

        local_sorted = even_sorted && odd_sorted;
        MPI_Allreduce(&local_sorted, &global_sorted, 1, MPI_C_BOOL, MPI_LAND, MPI_COMM_WORLD);  // Logical AND to ensure all processes are sorted

    }

    // Write the sorted data to output file
    MPI_File_open(MPI_COMM_WORLD, output_filename, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &output_file);
    MPI_File_write_at(output_file, sizeof(float) * data_start, data, local_n, MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&output_file);

    MPI_Finalize();
    return 0;
}
