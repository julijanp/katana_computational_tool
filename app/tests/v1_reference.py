"""Frozen copy of the KATANA v1 core functions (irradiation, transport, decay).

Used only by the regression tests to prove that the v2 vectorised engine
reproduces v1 voxel by voxel. Do not edit.
"""
import math
import numpy as np


def irradiation(matrix_irradiation_snail,N16_RR,delta_time,lambdaN16,irradiation_power):
    irradiation_power = irradiation_power*0.25 #MW to 250kW
    #print(irradiation_power)
    for j in range(6):
        for i in range(22):
            matrix_irradiation_snail[j][i]=(matrix_irradiation_snail[j][i]*math.exp(-lambdaN16*delta_time)+(irradiation_power*N16_RR[i]*(1-math.exp(-lambdaN16*delta_time))))
    return matrix_irradiation_snail
#transport of the water
def transport(matrix_irradiation_snail,matrix_measurement_snail,lambdaN16,delta_time,n_voxels_pipe1,n_voxels_pipe2,matrix_transport_pipe1,matrix_transport_pipe2):
    matrix_irradiation_snailt1 = np.zeros((6,22))
    matrix_measurement_snailt1 = np.zeros((6,22))
    matrix_transport_pipe1t1 = np.zeros((1,n_voxels_pipe1))
    matrix_transport_pipe2t1 = np.zeros((1,n_voxels_pipe2))
    ### irradiation snail ###
    for i in range(22):
        matrix_irradiation_snailt1[0][i-1]=matrix_irradiation_snail[0][i]
        matrix_irradiation_snailt1[2][i-1]=matrix_irradiation_snail[2][i]
        matrix_irradiation_snailt1[4][i-1]=matrix_irradiation_snail[4][i]
    for i in range(21):
        matrix_irradiation_snailt1[1][i+1]=matrix_irradiation_snail[1][i]
        matrix_irradiation_snailt1[3][i+1]=matrix_irradiation_snail[3][i]
        matrix_irradiation_snailt1[5][i+1]=matrix_irradiation_snail[5][i]
    #
    matrix_irradiation_snailt1[1][0]=matrix_irradiation_snail[0][0]
    matrix_irradiation_snailt1[2][21]=matrix_irradiation_snail[1][21]
    matrix_irradiation_snailt1[3][0]=matrix_irradiation_snail[2][0]
    matrix_irradiation_snailt1[4][21]=matrix_irradiation_snail[3][21]
    matrix_irradiation_snailt1[5][0]=matrix_irradiation_snail[4][0]

    ### measurement snail ###
    for i in range(21):
        matrix_measurement_snailt1[0][i+1]=matrix_measurement_snail[0][i]*math.exp(-lambdaN16*delta_time)
        matrix_measurement_snailt1[2][i+1]=matrix_measurement_snail[2][i]*math.exp(-lambdaN16*delta_time)
        matrix_measurement_snailt1[4][i+1]=matrix_measurement_snail[4][i]*math.exp(-lambdaN16*delta_time)
    for i in range(22):
        matrix_measurement_snailt1[1][i-1]=matrix_measurement_snail[1][i]*math.exp(-lambdaN16*delta_time)
        matrix_measurement_snailt1[3][i-1]=matrix_measurement_snail[3][i]*math.exp(-lambdaN16*delta_time)
        matrix_measurement_snailt1[5][i-1]=matrix_measurement_snail[5][i]*math.exp(-lambdaN16*delta_time)
    #
    matrix_measurement_snailt1[1][21]=matrix_measurement_snail[0][21]*math.exp(-lambdaN16*delta_time)
    matrix_measurement_snailt1[2][0]=matrix_measurement_snail[1][0]*math.exp(-lambdaN16*delta_time)
    matrix_measurement_snailt1[3][21]=matrix_measurement_snail[2][21]*math.exp(-lambdaN16*delta_time)
    matrix_measurement_snailt1[4][0]=matrix_measurement_snail[3][0]*math.exp(-lambdaN16*delta_time)
    matrix_measurement_snailt1[5][21]=matrix_measurement_snail[4][21]*math.exp(-lambdaN16*delta_time)

    ### transfere pipes ###
    
    for i in range(n_voxels_pipe1-1):
        matrix_transport_pipe1t1[0][i+1]=matrix_transport_pipe1[0][i]*math.exp(-lambdaN16*delta_time)
    for i in range(n_voxels_pipe2):
        matrix_transport_pipe2t1[0][i-1]=matrix_transport_pipe2[0][i]*math.exp(-lambdaN16*delta_time)

    matrix_measurement_snailt1[0][0]=matrix_transport_pipe1[0][n_voxels_pipe1-1]*math.exp(-lambdaN16*delta_time) #from transport pipe1 last voxel to measurement volume first voxel
    matrix_transport_pipe1t1[0][0]=matrix_irradiation_snail[5][21]*math.exp(-lambdaN16*delta_time) #from irradiation volume first voxel of transport pipe 1
    matrix_irradiation_snailt1[0][21]=matrix_transport_pipe2[0][0]*math.exp(-lambdaN16*delta_time) #from transport pipe 2 lastv voxel to irradiation volume first voxel
    matrix_transport_pipe2t1[0][n_voxels_pipe2-1]=matrix_measurement_snail[5][0]*math.exp(-lambdaN16*delta_time) #from measurement volume last voxel to transport pipe 2 first voxel

    return matrix_irradiation_snailt1,matrix_measurement_snailt1,matrix_transport_pipe1t1,matrix_transport_pipe2t1
#decay of water when pump stops
def decay(matrix_irradiation_snail,matrix_measurement_snail,lambdaN16,delta_time,n_voxels_pipe1,n_voxels_pipe2,matrix_transport_pipe1,matrix_transport_pipe2):
    ### irradiation snail ###
    for i in range(22):
        for j in range(6):
            #matrix_irradiation_snail[j][i] = matrix_irradiation_snail[j][i]*math.exp(-lambdaN16*delta_time)
            matrix_measurement_snail[j][i] = matrix_measurement_snail[j][i]*math.exp(-lambdaN16*delta_time)

    ### transfere pipes ###
    
    for i in range(n_voxels_pipe1):
        matrix_transport_pipe1[0][i] = matrix_transport_pipe1[0][i]*math.exp(-lambdaN16*delta_time)
    for i in range(n_voxels_pipe2):
        matrix_transport_pipe2[0][i] = matrix_transport_pipe2[0][i]*math.exp(-lambdaN16*delta_time)

    

    return matrix_irradiation_snail,matrix_measurement_snail,matrix_transport_pipe1,matrix_transport_pipe2
