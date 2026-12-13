#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define MAX_LINE 16384
#define MAX_LAYERS 20
#define MAX_ACTIVATION 32

#define EPSILON 1e-8
#define LEAKY_ALPHA 0.01
typedef struct {
    int rows;
    int cols;
    double *data;
} Matrix;


Matrix create_matrix(int rows, int cols)
{
    Matrix m;

    m.rows = rows;
    m.cols = cols;

    m.data = (double *)calloc(
        rows * cols,
        sizeof(double)
    );

    if (m.data == NULL) {
        printf("Memory allocation failed.\n");
        exit(1);
    }

    return m;
}


void free_matrix(Matrix *m)
{
    if (m->data != NULL) {
        free(m->data);
        m->data = NULL;
    }

    m->rows = 0;
    m->cols = 0;
}


double get_value(Matrix *m, int row, int col)
{
    return m->data[row * m->cols + col];
}


void set_value(
    Matrix *m,
    int row,
    int col,
    double value
)
{
    m->data[row * m->cols + col] = value;
}


void fill_matrix(Matrix *m, double value)
{
    int size = m->rows * m->cols;

    for (int i = 0; i < size; i++)
        m->data[i] = value;
}


double random_uniform()
{
    return (double)rand() / RAND_MAX;
}


double random_normal()
{
    double u1 = random_uniform();
    double u2 = random_uniform();

    if (u1 < 1e-10)
        u1 = 1e-10;

    return sqrt(-2.0 * log(u1))
           * cos(2.0 * M_PI * u2);
}
double sigmoid(double z)
{
    if (z > 500)
        z = 500;

    if (z < -500)
        z = -500;

    return 1.0 / (1.0 + exp(-z));
}


double relu(double z)
{
    return z > 0 ? z : 0;
}


double leaky_relu(double z)
{
    return z > 0 ? z : LEAKY_ALPHA * z;
}


double tanh_activation(double z)
{
    return tanh(z);
}


double linear(double z)
{
    return z;
}
double activation_derivative(
    double z,
    const char *activation
)
{
    if (strcmp(activation, "sigmoid") == 0) {

        double a = sigmoid(z);

        return a * (1.0 - a);
    }

    if (strcmp(activation, "relu") == 0)
        return z > 0 ? 1.0 : 0.0;

    if (strcmp(activation, "leakyrelu") == 0)
        return z > 0 ? 1.0 : LEAKY_ALPHA;

    if (strcmp(activation, "tanh") == 0) {

        double t = tanh(z);

        return 1.0 - t * t;
    }

    if (strcmp(activation, "linear") == 0)
        return 1.0;

    return 1.0;
}
void apply_activation(
    Matrix *Z,
    Matrix *A,
    const char *activation
)
{

    if (strcmp(activation, "softmax") == 0) {

        for (int j = 0; j < Z->cols; j++) {

            double max_value =
                get_value(Z, 0, j);

            for (int i = 1; i < Z->rows; i++) {

                double value =
                    get_value(Z, i, j);

                if (value > max_value)
                    max_value = value;
            }

            double sum = 0.0;

            for (int i = 0; i < Z->rows; i++) {

                double e =
                    exp(
                        get_value(Z, i, j)
                        - max_value
                    );

                set_value(A, i, j, e);

                sum += e;
            }

            for (int i = 0; i < Z->rows; i++) {

                double value =
                    get_value(A, i, j)
                    / sum;

                set_value(
                    A,
                    i,
                    j,
                    value
                );
            }
        }

        return;
    }


    for (int i = 0; i < Z->rows; i++) {

        for (int j = 0; j < Z->cols; j++) {

            double z =
                get_value(Z, i, j);

            double a;

            if (strcmp(activation, "sigmoid") == 0)
                a = sigmoid(z);

            else if (strcmp(activation, "relu") == 0)
                a = relu(z);

            else if (strcmp(activation, "leakyrelu") == 0)
                a = leaky_relu(z);

            else if (strcmp(activation, "tanh") == 0)
                a = tanh_activation(z);

            else if (strcmp(activation, "linear") == 0)
                a = linear(z);

            else {
                printf(
                    "Unknown activation: %s\n",
                    activation
                );

                exit(1);
            }

            set_value(A, i, j, a);
        }
    }
}

void matrix_multiply(
    Matrix *A,
    Matrix *B,
    Matrix *C
)
{
    if (A->cols != B->rows) {

        printf(
            "Matrix multiplication error: "
            "%d x %d cannot multiply %d x %d\n",
            A->rows,
            A->cols,
            B->rows,
            B->cols
        );

        exit(1);
    }


    for (int i = 0; i < A->rows; i++) {

        for (int j = 0; j < B->cols; j++) {

            double sum = 0.0;

            for (int k = 0; k < A->cols; k++) {

                sum +=
                    get_value(A, i, k)
                    *
                    get_value(B, k, j);
            }

            set_value(
                C,
                i,
                j,
                sum
            );
        }
    }
}
void add_bias(
    Matrix *Z,
    Matrix *B
)
{
    for (int i = 0; i < Z->rows; i++) {

        for (int j = 0; j < Z->cols; j++) {

            double value =
                get_value(Z, i, j)
                +
                get_value(B, i, 0);

            set_value(
                Z,
                i,
                j,
                value
            );
        }
    }
}
typedef struct {

    int L;

    int *neurons;

    char **activation;

    double learning_rate;

    int m;

    Matrix *W;
    Matrix *B;

    Matrix *Z;
    Matrix *A;

    Matrix *VdW;
    Matrix *VdB;

    Matrix *SdW;
    Matrix *SdB;

    int t;

} NeuralNetwork;
void initialize_network(
    NeuralNetwork *nn,
    int input_features,
    int layers,
    int *neurons,
    char **activations,
    int samples,
    double learning_rate
)
{
    nn->L = layers;

    nn->m = samples;

    nn->learning_rate =
        learning_rate;

    nn->t = 0;

    nn->neurons =
        (int *)malloc(
            (layers + 1)
            * sizeof(int)
        );

    nn->neurons[0] =
        input_features;


    for (int l = 1; l <= layers; l++)
        nn->neurons[l] =
            neurons[l];



    nn->activation =
        (char **)malloc(
            (layers + 1)
            * sizeof(char *)
        );

    for (int l = 1; l <= layers; l++) {

        nn->activation[l] =
            (char *)malloc(
                MAX_ACTIVATION
            );

        strcpy(
            nn->activation[l],
            activations[l]
        );
    }
    nn->W =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );

    nn->B =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );

    nn->Z =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );

    nn->A =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );

    nn->VdW =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );

    nn->VdB =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );

    nn->SdW =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );

    nn->SdB =
        (Matrix *)malloc(
            (layers + 1)
            * sizeof(Matrix)
        );
    for (int l = 1; l <= layers; l++) {

        int current =
            nn->neurons[l];

        int previous =
            nn->neurons[l - 1];


        nn->W[l] =
            create_matrix(
                current,
                previous
            );

        nn->B[l] =
            create_matrix(
                current,
                1
            );

        double scale =
            sqrt(2.0 / previous);


        for (int i = 0;
             i < current;
             i++) {

            for (int j = 0;
                 j < previous;
                 j++) {

                set_value(
                    &nn->W[l],
                    i,
                    j,
                    random_normal()
                    * scale
                );
            }
        }


        /*
           Z and A
        */

        nn->Z[l] =
            create_matrix(
                current,
                samples
            );

        nn->A[l] =
            create_matrix(
                current,
                samples
            );


        /*
           Adam
        */

        nn->VdW[l] =
            create_matrix(
                current,
                previous
            );

        nn->VdB[l] =
            create_matrix(
                current,
                1
            );

        nn->SdW[l] =
            create_matrix(
                current,
                previous
            );

        nn->SdB[l] =
            create_matrix(
                current,
                1
            );
    }


    nn->A[0] =
        create_matrix(
            input_features,
            samples
        );
}


void forward(
    NeuralNetwork *nn,
    Matrix *X
)
{
    for (int i = 0; i < X->rows; i++) {

        for (int j = 0; j < X->cols; j++) {

            set_value(
                &nn->A[0],
                i,
                j,
                get_value(X, i, j)
            );
        }
    }


    for (int l = 1;
         l <= nn->L;
         l++) {

        matrix_multiply(
            &nn->W[l],
            &nn->A[l - 1],
            &nn->Z[l]
        );


        add_bias(
            &nn->Z[l],
            &nn->B[l]
        );


        apply_activation(
            &nn->Z[l],
            &nn->A[l],
            nn->activation[l]
        );
    }
}


/* ============================================================
   BINARY CROSS ENTROPY
   ============================================================ */

double binary_cross_entropy(
    Matrix *Y,
    Matrix *A
)
{
    double cost = 0.0;

    for (int j = 0;
         j < Y->cols;
         j++) {

        double y =
            get_value(Y, 0, j);

        double a =
            get_value(A, 0, j);

        cost +=
            y * log(a + EPSILON)
            +
            (1.0 - y)
            *
            log(
                1.0 - a
                + EPSILON
            );
    }

    return
        -cost / Y->cols;
}

double backward(
    NeuralNetwork *nn,
    Matrix *Y
)
{
    int L = nn->L;
    int m = nn->m;


    double cost =
        binary_cross_entropy(
            Y,
            &nn->A[L]
        );

    Matrix *dA =
        (Matrix *)malloc(
            (L + 1)
            * sizeof(Matrix)
        );

    Matrix *dZ =
        (Matrix *)malloc(
            (L + 1)
            * sizeof(Matrix)
        );

    Matrix *dW =
        (Matrix *)malloc(
            (L + 1)
            * sizeof(Matrix)
        );

    Matrix *dB =
        (Matrix *)malloc(
            (L + 1)
            * sizeof(Matrix)
        );


    for (int l = 1; l <= L; l++) {

        dA[l] =
            create_matrix(
                nn->A[l].rows,
                nn->A[l].cols
            );

        dZ[l] =
            create_matrix(
                nn->Z[l].rows,
                nn->Z[l].cols
            );

        dW[l] =
            create_matrix(
                nn->W[l].rows,
                nn->W[l].cols
            );

        dB[l] =
            create_matrix(
                nn->B[l].rows,
                nn->B[l].cols
            );
    }

    for (int j = 0;
         j < m;
         j++) {

        double y =
            get_value(Y, 0, j);

        double a =
            get_value(
                &nn->A[L],
                0,
                j
            );


        double value =
            -(
                y / (a + EPSILON)
                -
                (1.0 - y)
                /
                (1.0 - a + EPSILON)
            );


        set_value(
            &dA[L],
            0,
            j,
            value
        );
    }


    /*
       Backpropagate
    */

    for (int l = L;
         l >= 1;
         l--) {


        /*
           dZ =
           dA * activation derivative
        */

        for (int i = 0;
             i < nn->Z[l].rows;
             i++) {

            for (int j = 0;
                 j < m;
                 j++) {

                double derivative =
                    activation_derivative(
                        get_value(
                            &nn->Z[l],
                            i,
                            j
                        ),
                        nn->activation[l]
                    );


                double value =
                    get_value(
                        &dA[l],
                        i,
                        j
                    )
                    *
                    derivative;


                set_value(
                    &dZ[l],
                    i,
                    j,
                    value
                );
            }
        }


        /*
           dW =
           (1/m) dZ @ A_previous.T
        */

        for (int i = 0;
             i < nn->W[l].rows;
             i++) {

            for (int j = 0;
                 j < nn->W[l].cols;
                 j++) {

                double sum = 0.0;


                for (int k = 0;
                     k < m;
                     k++) {

                    sum +=
                        get_value(
                            &dZ[l],
                            i,
                            k
                        )
                        *
                        get_value(
                            &nn->A[l - 1],
                            j,
                            k
                        );
                }


                set_value(
                    &dW[l],
                    i,
                    j,
                    sum / m
                );
            }
        }


        /*
           dB
        */

        for (int i = 0;
             i < nn->B[l].rows;
             i++) {

            double sum = 0.0;

            for (int j = 0;
                 j < m;
                 j++) {

                sum +=
                    get_value(
                        &dZ[l],
                        i,
                        j
                    );
            }

            set_value(
                &dB[l],
                i,
                0,
                sum / m
            );
        }


        /*
           dA(previous) =
           W.T @ dZ
        */

        if (l > 1) {

            for (int i = 0;
                 i < nn->A[l - 1].rows;
                 i++) {

                for (int j = 0;
                     j < m;
                     j++) {

                    double sum = 0.0;


                    for (int k = 0;
                         k < nn->W[l].rows;
                         k++) {

                        sum +=
                            get_value(
                                &nn->W[l],
                                k,
                                i
                            )
                            *
                            get_value(
                                &dZ[l],
                                k,
                                j
                            );
                    }


                    set_value(
                        &dA[l - 1],
                        i,
                        j,
                        sum
                    );
                }
            }
        }
    }


    double beta1 = 0.9;
    double beta2 = 0.999;

    nn->t++;


    double correction1 =
        1.0 -
        pow(beta1, nn->t);

    double correction2 =
        1.0 -
        pow(beta2, nn->t);


    for (int l = 1;
         l <= L;
         l++) {


        /*
           Update W
        */

        for (int i = 0;
             i < nn->W[l].rows;
             i++) {

            for (int j = 0;
                 j < nn->W[l].cols;
                 j++) {

                int index =
                    i * nn->W[l].cols
                    + j;


                double gradient =
                    dW[l].data[index];


                /*
                   First moment
                */

                nn->VdW[l].data[index] =
                    beta1
                    *
                    nn->VdW[l].data[index]
                    +
                    (1.0 - beta1)
                    *
                    gradient;


                /*
                   Second moment
                */

                nn->SdW[l].data[index] =
                    beta2
                    *
                    nn->SdW[l].data[index]
                    +
                    (1.0 - beta2)
                    *
                    gradient
                    *
                    gradient;


                /*
                   Bias correction
                */

                double v =
                    nn->VdW[l].data[index]
                    /
                    correction1;


                double s =
                    nn->SdW[l].data[index]
                    /
                    correction2;


                /*
                   Adam update
                */

                nn->W[l].data[index]
                    -=
                    nn->learning_rate
                    *
                    v
                    /
                    (
                        sqrt(s)
                        + EPSILON
                    );
            }
        }


        /*
           Update B
        */

        for (int i = 0;
             i < nn->B[l].rows;
             i++) {

            double gradient =
                dB[l].data[i];


            nn->VdB[l].data[i] =
                beta1
                *
                nn->VdB[l].data[i]
                +
                (1.0 - beta1)
                *
                gradient;


            nn->SdB[l].data[i] =
                beta2
                *
                nn->SdB[l].data[i]
                +
                (1.0 - beta2)
                *
                gradient
                *
                gradient;


            double v =
                nn->VdB[l].data[i]
                /
                correction1;


            double s =
                nn->SdB[l].data[i]
                /
                correction2;


            nn->B[l].data[i]
                -=
                nn->learning_rate
                *
                v
                /
                (
                    sqrt(s)
                    + EPSILON
                );
        }
    }


    /*
       Free gradients
    */

    for (int l = 1;
         l <= L;
         l++) {

        free_matrix(&dA[l]);
        free_matrix(&dZ[l]);
        free_matrix(&dW[l]);
        free_matrix(&dB[l]);
    }


    free(dA);
    free(dZ);
    free(dW);
    free(dB);


    return cost;
}
int count_columns(char *line)
{
    int count = 1;

    for (int i = 0;
         line[i] != '\0';
         i++) {

        if (line[i] == ',')
            count++;
    }

    return count;
}


int count_rows(FILE *file)
{
    char line[MAX_LINE];

    int rows = 0;


    fgets(
        line,
        MAX_LINE,
        file
    );


    while (
        fgets(
            line,
            MAX_LINE,
            file
        ) != NULL
    ) {

        if (strlen(line) > 1)
            rows++;
    }


    return rows;
}
int load_csv(
    const char *filename,
    Matrix *X,
    Matrix *Y,
    int *samples,
    int *features
)
{
    FILE *file =
        fopen(
            filename,
            "r"
        );


    if (file == NULL) {

        printf(
            "Could not open file: %s\n",
            filename
        );

        return 0;
    }


    char line[MAX_LINE];

    if (
        fgets(
            line,
            MAX_LINE,
            file
        ) == NULL
    ) {

        printf("CSV is empty.\n");

        fclose(file);

        return 0;
    }


    int columns =
        count_columns(line);


    *features =
        columns - 1;



    *samples = 0;


    while (
        fgets(
            line,
            MAX_LINE,
            file
        ) != NULL
    ) {

        if (strlen(line) > 1)
            (*samples)++;
    }


    rewind(file);


    fgets(
        line,
        MAX_LINE,
        file
    );
    *X =
        create_matrix(
            *features,
            *samples
        );


    *Y =
        create_matrix(
            1,
            *samples
        );


    int row = 0;


    while (
        fgets(
            line,
            MAX_LINE,
            file
        ) != NULL
    ) {

        if (strlen(line) <= 1)
            continue;

        line[
            strcspn(
                line,
                "\r\n"
            )
        ] = '\0';


        char *token =
            strtok(
                line,
                ","
            );


        int column = 0;


        while (
            token != NULL
        ) {

            double value =
                atof(token);


            if (
                column
                <
                *features
            ) {

                set_value(
                    X,
                    column,
                    row,
                    value
                );
            }

            else {

                set_value(
                    Y,
                    0,
                    row,
                    value
                );
            }


            column++;


            token =
                strtok(
                    NULL,
                    ","
                );
        }


        row++;
    }


    fclose(file);

    return 1;
}


void normalize(
    Matrix *X
)
{
    for (int i = 0;
         i < X->rows;
         i++) {

        double mean = 0.0;

        for (int j = 0;
             j < X->cols;
             j++) {

            mean +=
                get_value(
                    X,
                    i,
                    j
                );
        }


        mean /=
            X->cols;


        double variance = 0.0;


        for (int j = 0;
             j < X->cols;
             j++) {

            double diff =
                get_value(
                    X,
                    i,
                    j
                )
                -
                mean;


            variance +=
                diff * diff;
        }


        variance /=
            X->cols;


        double std =
            sqrt(variance);



        if (std < 1e-12)
            std = 1.0;


        for (int j = 0;
             j < X->cols;
             j++) {

            double value =
                get_value(
                    X,
                    i,
                    j
                );


            value =
                (value - mean)
                / std;


            set_value(
                X,
                i,
                j,
                value
            );
        }
    }
}

void shuffle_data(
    Matrix *X,
    Matrix *Y
)
{
    for (int i = X->cols - 1;
         i > 0;
         i--) {

        int j =
            rand() % (i + 1);


        for (int feature = 0;
             feature < X->rows;
             feature++) {

            double temp =
                get_value(
                    X,
                    feature,
                    i
                );


            set_value(
                X,
                feature,
                i,
                get_value(
                    X,
                    feature,
                    j
                )
            );


            set_value(
                X,
                feature,
                j,
                temp
            );
        }



        double temp =
            get_value(
                Y,
                0,
                i
            );


        set_value(
            Y,
            0,
            i,
            get_value(
                Y,
                0,
                j
            )
        );


        set_value(
            Y,
            0,
            j,
            temp
        );
    }
}


void split_data(
    Matrix *X,
    Matrix *Y,
    double train_ratio,
    Matrix *X_train,
    Matrix *Y_train,
    Matrix *X_test,
    Matrix *Y_test
)
{
    int train_size =
        (int)(
            X->cols
            *
            train_ratio
        );


    int test_size =
        X->cols
        -
        train_size;


    *X_train =
        create_matrix(
            X->rows,
            train_size
        );


    *Y_train =
        create_matrix(
            1,
            train_size
        );


    *X_test =
        create_matrix(
            X->rows,
            test_size
        );


    *Y_test =
        create_matrix(
            1,
            test_size
        );


    for (int i = 0;
         i < train_size;
         i++) {

        for (int f = 0;
             f < X->rows;
             f++) {

            set_value(
                X_train,
                f,
                i,
                get_value(
                    X,
                    f,
                    i
                )
            );
        }


        set_value(
            Y_train,
            0,
            i,
            get_value(
                Y,
                0,
                i
            )
        );
    }


    for (int i = 0;
         i < test_size;
         i++) {

        int source =
            train_size + i;


        for (int f = 0;
             f < X->rows;
             f++) {

            set_value(
                X_test,
                f,
                i,
                get_value(
                    X,
                    f,
                    source
                )
            );
        }


        set_value(
            Y_test,
            0,
            i,
            get_value(
                Y,
                0,
                source
            )
        );
    }
}


void predict(
    NeuralNetwork *nn,
    Matrix *X,
    Matrix *prediction
)
{
    int samples =
        X->cols;


    Matrix A =
        create_matrix(
            X->rows,
            samples
        );

    for (int i = 0;
         i < X->rows;
         i++) {

        for (int j = 0;
             j < X->cols;
             j++) {

            set_value(
                &A,
                i,
                j,
                get_value(
                    X,
                    i,
                    j
                )
            );
        }
    }


    for (int l = 1;
         l <= nn->L;
         l++) {

        Matrix Z =
            create_matrix(
                nn->neurons[l],
                samples
            );


        Matrix next_A =
            create_matrix(
                nn->neurons[l],
                samples
            );


        matrix_multiply(
            &nn->W[l],
            &A,
            &Z
        );


        add_bias(
            &Z,
            &nn->B[l]
        );


        apply_activation(
            &Z,
            &next_A,
            nn->activation[l]
        );


        free_matrix(&A);

        free_matrix(&Z);

        A = next_A;
    }
    for (int j = 0;
         j < samples;
         j++) {

        double probability =
            get_value(
                &A,
                0,
                j
            );


        set_value(
            prediction,
            0,
            j,
            probability >= 0.5
                ? 1
                : 0
        );
    }


    free_matrix(&A);
}


/* ============================================================
   ACCURACY
   ============================================================ */

double calculate_accuracy(
    Matrix *Y,
    Matrix *prediction
)
{
    int correct = 0;


    for (int i = 0;
         i < Y->cols;
         i++) {

        int actual =
            (int)get_value(
                Y,
                0,
                i
            );


        int predicted =
            (int)get_value(
                prediction,
                0,
                i
            );


        if (actual == predicted)
            correct++;
    }


    return
        100.0
        *
        correct
        /
        Y->cols;
}


/* ============================================================
   CONFUSION MATRIX
   ============================================================ */

void confusion_matrix(
    Matrix *Y,
    Matrix *prediction
)
{
    int TP = 0;
    int TN = 0;
    int FP = 0;
    int FN = 0;


    for (int i = 0;
         i < Y->cols;
         i++) {

        int actual =
            (int)get_value(
                Y,
                0,
                i
            );


        int predicted =
            (int)get_value(
                prediction,
                0,
                i
            );


        if (actual == 1 &&
            predicted == 1)
            TP++;

        else if (
            actual == 0 &&
            predicted == 0
        )
            TN++;

        else if (
            actual == 0 &&
            predicted == 1
        )
            FP++;

        else if (
            actual == 1 &&
            predicted == 0
        )
            FN++;
    }


    printf("\n");
    printf("==============================\n");
    printf("      CONFUSION MATRIX\n");
    printf("==============================\n");

    printf("\n");
    printf("                 Predicted\n");
    printf("                  0     1\n");

    printf(
        "Actual  0      %4d  %4d\n",
        TN,
        FP
    );

    printf(
        "        1      %4d  %4d\n",
        FN,
        TP
    );


    printf("\n");

    printf("True Negatives : %d\n", TN);
    printf("False Positives: %d\n", FP);
    printf("False Negatives: %d\n", FN);
    printf("True Positives : %d\n", TP);
}


/* ============================================================
   FREE NETWORK
   ============================================================ */

void free_network(
    NeuralNetwork *nn
)
{
    for (int l = 1;
         l <= nn->L;
         l++) {

        free_matrix(&nn->W[l]);
        free_matrix(&nn->B[l]);

        free_matrix(&nn->Z[l]);
        free_matrix(&nn->A[l]);

        free_matrix(&nn->VdW[l]);
        free_matrix(&nn->VdB[l]);

        free_matrix(&nn->SdW[l]);
        free_matrix(&nn->SdB[l]);

        free(
            nn->activation[l]
        );
    }


    free(nn->neurons);
    free(nn->activation);

    free(nn->W);
    free(nn->B);

    free(nn->Z);
    free(nn->A);

    free(nn->VdW);
    free(nn->VdB);

    free(nn->SdW);
    free(nn->SdB);
}


/* ============================================================
   MAIN
   ============================================================ */

int main()
{
    srand(
        (unsigned int)time(NULL)
    );


    printf("\n");
    printf("============================================\n");
    printf("       C DEEP NEURAL NETWORK\n");
    printf("============================================\n");


    /*
       =========================================
       LOAD CSV
       =========================================
    */

    char filename[512];


    printf("\nEnter CSV file path: ");

    scanf(
        "%511s",
        filename
    );


    Matrix X;
    Matrix Y;

    int samples;
    int features;


    if (
        !load_csv(
            filename,
            &X,
            &Y,
            &samples,
            &features
        )
    ) {

        return 1;
    }


    printf("\nCSV loaded successfully.\n");

    printf(
        "Samples : %d\n",
        samples
    );

    printf(
        "Features: %d\n",
        features
    );



    shuffle_data(
        &X,
        &Y
    );

    normalize(&X);
    Matrix X_train;
    Matrix Y_train;

    Matrix X_test;
    Matrix Y_test;


    split_data(
        &X,
        &Y,
        0.80,
        &X_train,
        &Y_train,
        &X_test,
        &Y_test
    );


    printf("\n");
    printf("Training samples: %d\n",
           X_train.cols);

    printf("Testing samples : %d\n",
           X_test.cols);


    /*
       =========================================
       NETWORK CONFIGURATION
       =========================================
    */

    int layers;


    printf("\n");
    printf("Enter number of layers: ");

    scanf(
        "%d",
        &layers
    );


    if (
        layers < 1 ||
        layers > MAX_LAYERS
    ) {

        printf(
            "Layers must be between 1 and %d.\n",
            MAX_LAYERS
        );

        return 1;
    }


    /*
       neurons[0] = input features
    */

    int neurons[MAX_LAYERS + 1];


    neurons[0] =
        features;


    char activation_storage
        [MAX_LAYERS + 1]
        [MAX_ACTIVATION];


    char *activations
        [MAX_LAYERS + 1];


    for (int l = 1;
         l <= layers;
         l++) {

        printf(
            "\nHow many neurons in layer %d: ",
            l
        );


        scanf(
            "%d",
            &neurons[l]
        );


        printf(
            "Activation for layer %d "
            "(relu/sigmoid/tanh/leakyrelu/linear): ",
            l
        );


        scanf(
            "%31s",
            activation_storage[l]
        );


        activations[l] =
            activation_storage[l];
    }


    /*
       =========================================
       LEARNING RATE
       =========================================
    */

    double learning_rate;


    printf(
        "\nLearning rate "
        "(recommended 0.001): "
    );


    scanf(
        "%lf",
        &learning_rate
    );


    /*
       =========================================
       EPOCHS
       =========================================
    */

    int epochs;


    printf(
        "Number of epochs: "
    );


    scanf(
        "%d",
        &epochs
    );


    /*
       =========================================
       INITIALIZE NETWORK
       =========================================
    */

    NeuralNetwork nn;


    initialize_network(
        &nn,
        features,
        layers,
        neurons,
        activations,
        X_train.cols,
        learning_rate
    );


    /*
       =========================================
       TRAIN
       =========================================
    */

    printf("\n");
    printf("============================================\n");
    printf("               TRAINING\n");
    printf("============================================\n");


    for (int epoch = 0;
         epoch < epochs;
         epoch++) {


        /*
           Forward
        */

        forward(
            &nn,
            &X_train
        );


        /*
           Backpropagation + Adam
        */

        double cost =
            backward(
                &nn,
                &Y_train
            );


        /*
           Print every 100 epochs
        */

        if (
            epoch % 100 == 0 ||
            epoch == epochs - 1
        ) {

            printf(
                "Epoch %5d / %5d    Loss: %.8f\n",
                epoch + 1,
                epochs,
                cost
            );
        }
    }


    /*
       =========================================
       TEST
       =========================================
    */

    Matrix prediction;


    prediction =
        create_matrix(
            1,
            X_test.cols
        );


    predict(
        &nn,
        &X_test,
        &prediction
    );


    /*
       =========================================
       ACCURACY
       =========================================
    */

    double accuracy =
        calculate_accuracy(
            &Y_test,
            &prediction
        );


    printf("\n");
    printf("============================================\n");
    printf("             MODEL RESULTS\n");
    printf("============================================\n");


    printf(
        "\nTest Accuracy: %.2f%%\n",
        accuracy
    );


    /*
       =========================================
       CONFUSION MATRIX
       =========================================
    */

    confusion_matrix(
        &Y_test,
        &prediction
    );


    /*
       =========================================
       CLEANUP
       =========================================
    */

    free_matrix(&X);
    free_matrix(&Y);

    free_matrix(&X_train);
    free_matrix(&Y_train);

    free_matrix(&X_test);
    free_matrix(&Y_test);

    free_matrix(&prediction);

    free_network(&nn);


    printf("\n");
    printf("Program finished.\n");


    return 0;
}