// Ensemble 2.3.0 libisp_gcc.a retains unused MPI sensor wrapper references.
// OV5675 is controlled by the CMSIS CPI driver and InitAeSnsFunc. Reject
// attempts to use the alternative, unavailable VSI sensor registry.
#include <stdint.h>
#include "vsi_comm_isp.h"
#include "vsios_type.h"
#include "isp.h"
#include "vsi_comm_ae.h"
#include "vsi_comm_sns.h"
volatile unsigned unsupported_sensor_calls;
int VSI_ISP_SnsRegCallBack(ISP_PORT port, ISP_SNS_OBJ_S *obj, vsi_u8_t dev) {
    (void)port; (void)obj; (void)dev;
    unsupported_sensor_calls++;
    return -1;
}
int VSI_ISP_SnsUnRegCallBack(ISP_PORT port) {
    (void)port;
    unsupported_sensor_calls++;
    return -1;
}
vsi_bool_t VSI_ISP_SnsCfgIsBusy(ISP_PORT port) {
    (void)port;
    unsupported_sensor_calls++;
    return 0;
}
vsi_bool_t VSI_ISP_SnsStreamStatus(ISP_PORT port) {
    (void)port;
    unsupported_sensor_calls++;
    return 0;
}
