// USB DMA can only access the nonsecure window in HP DTCM.
// SDSIO serializes bulk sends and waits for completion before reusing this buffer.
#include <string.h>
#include "rl_usb.h"
#include "sds_config.h"

static uint8_t tx[SDS_IO_TRANSFER_SIZE] __attribute__((section("usb_dma_buf"), aligned(32)));
extern usbStatus __real_USBD_EndpointWrite(uint8_t, uint8_t, const uint8_t *, uint32_t);

usbStatus __wrap_USBD_EndpointWrite(uint8_t dev, uint8_t ep, const uint8_t *data, uint32_t len)
{
    if (len > sizeof tx) return usbInvalidParameter;
    if (len) memcpy(tx, data, len);
    return __real_USBD_EndpointWrite(dev, ep, tx, len);
}
