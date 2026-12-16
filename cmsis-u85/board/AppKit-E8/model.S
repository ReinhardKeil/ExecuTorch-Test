/* Persist one PTE across the two available MRAM windows. The linker
 * supplies adjacent SRAM execution addresses and startup copies both. */
.section .model_first,"a",%progbits
.balign 32
.global appkit_model
appkit_model:
.incbin "Faces.pte", 0, 524288

.section .model_rest,"a",%progbits
.balign 32
.incbin "Faces.pte", 524288
.global appkit_model_end
appkit_model_end:
