#include "msp.h"
#include <stdint.h>
#include <stdio.h>
#include <math.h>

#include "inc/Clock.h"
#include "inc/CortexM.h"
#include "inc/GPIO.h"
#include "inc/EUSCI_A0_UART.h"
#include "inc/Motor.h"
#include "inc/Bumper_Switches.h"
#include "inc/BLE_UART.h"
#include "inc/LD19_Lidar.h"

// Initialize constant PWM duty cycle values for the motors
//#define PWM_NOMINAL 3000

// Motor duty cycles (PWM period = 15000 counts)
#define PWM_DRIVE   6000    // 40% for FORWARD / BACKWARD
#define PWM_TURN    4500    // 30% for LEFT / RIGHT

// HC-05 baud rate after running the one-time setup below
#define HC05_BAUD_RATE 115200

// Set to 1, flash, and run ONCE with the HC-05 in AT mode to change its baud
// rate to 115200. Then set back to 0 and flash again.
#define CONFIGURE_HC05 0

// Lidar frames sent to the laptop: 72 values, one per 5 degrees
#define FRAME_BINS          72
#define FRAME_DEG_PER_BIN   5

// Stop driving forward if something is closer than this in front (mm)
#define LIDAR_STOP_DISTANCE_MM 250

// Set by the bumper interrupt, cleared after the collision is handled
volatile uint8_t collision_detected = 0;

// 1 while the robot is driving forward from a FORWARD command
uint8_t moving_forward = 0;

// Called from the Port 4 ISR when any bump switch is pressed
void Bumper_Switches_Handler(uint8_t bumper_switch_state)
{
    // Ignore bounces and repeat hits while a collision is already being handled
    if (collision_detected == 0)
    {
        collision_detected = 1;
        Motor_Stop();
    }
}

void Handle_Collision()
{
    moving_forward = 0;

    // Let the bump switch settle
    Clock_Delay1ms(200);

    // Back up at 30% duty cycle
    Motor_Backward(4500, 4500);
    Clock_Delay1ms(1000);

    // Turn right at 10% duty cycle
    Motor_Right(1500, 1500);
    Clock_Delay1ms(1000);

    Motor_Stop();

    BLE_UART_OutString("Collision handled\r\n");

    collision_detected = 0;
}

void Process_BLE_UART_Data(char BLE_UART_Buffer[])
{
    // Any command other than FORWARD ends forward driving
    moving_forward = 0;

    if (Check_BLE_UART_Data(BLE_UART_Buffer, "RGB LED GREEN"))
    {
        LED2_Output(RGB_LED_GREEN);
    }
    else if (Check_BLE_UART_Data(BLE_UART_Buffer, "RGB LED OFF"))
    {
        LED2_Output(RGB_LED_OFF);
    }
    else if (Check_BLE_UART_Data(BLE_UART_Buffer, "FORWARD"))
    {
        Motor_Forward(PWM_DRIVE, PWM_DRIVE);
        moving_forward = 1;
    }
    else if (Check_BLE_UART_Data(BLE_UART_Buffer, "BACKWARD"))
    {
        Motor_Backward(PWM_DRIVE, PWM_DRIVE);
    }
    else if (Check_BLE_UART_Data(BLE_UART_Buffer, "LEFT"))
    {
        Motor_Left(PWM_TURN, PWM_TURN);
    }
    else if (Check_BLE_UART_Data(BLE_UART_Buffer, "RIGHT"))
    {
        Motor_Right(PWM_TURN, PWM_TURN);
    }
    else if (Check_BLE_UART_Data(BLE_UART_Buffer, "STOP"))
    {
        Motor_Stop();
    }
    else
    {
        printf("BLE UART Command Not Found\n");
        BLE_UART_OutString("Command Not Found\r\n");
        return;
    }

    // Echo the command back so the PC knows it was received
    BLE_UART_OutString("OK: ");
    BLE_UART_OutString(BLE_UART_Buffer);
    BLE_UART_OutString("\r\n");
}

/**
 * Sends the latest lidar scan to the laptop over the HC-05.
 *
 * Frame (148 bytes):
 *   0xAA 0x55             start marker
 *   72                    number of distances
 *   72 x [low, high]      distance in mm, bin 0 = front, clockwise, 5 degrees each
 *   checksum              (sum of bytes from the count to the last distance) & 0xFF
 *
 * Each bin keeps the closest reading within +/- 2 degrees of its center.
 * At 115200 baud the frame takes about 13 ms to send.
 */
void Send_Lidar_Frame(void)
{
    const uint16_t *scan = LD19_Get_Scan();
    uint8_t checksum = FRAME_BINS;

    BLE_UART_OutChar(0xAA);
    BLE_UART_OutChar(0x55);
    BLE_UART_OutChar(FRAME_BINS);

    for (int bin = 0; bin < FRAME_BINS; bin++)
    {
        uint16_t closest = 0;

        for (int k = -2; k <= 2; k++)
        {
            int angle = (bin * FRAME_DEG_PER_BIN + k + 360) % 360;
            uint16_t distance = scan[angle];

            if (distance != 0 && (closest == 0 || distance < closest))
            {
                closest = distance;
            }
        }

        uint8_t low = closest & 0xFF;
        uint8_t high = (closest >> 8) & 0xFF;

        BLE_UART_OutChar(low);
        BLE_UART_OutChar(high);
        checksum += low + high;
    }

    BLE_UART_OutChar(checksum);
}

/**
 * Prints whatever the HC-05 replies within timeout_ms (used only for AT setup).
 */
void HC05_Print_Response(uint32_t timeout_ms)
{
    for (uint32_t t = 0; t < timeout_ms; t++)
    {
        while (BLE_UART_Available())
        {
            printf("%c", BLE_UART_InChar());
        }
        Clock_Delay1ms(1);
    }
    printf("\n");
}

/**
 * One-time HC-05 setup. The module must be in AT mode:
 * hold its button while plugging in power, LED blinks slowly (about every 2 s).
 * AT mode always talks at 38400 baud.
 */
void HC05_Configure(void)
{
    BLE_UART_Init(38400);
    Clock_Delay1ms(500);

    printf("Sending AT...\n");
    BLE_UART_OutString("AT\r\n");
    HC05_Print_Response(1000);

    printf("Setting baud rate to 115200...\n");
    BLE_UART_OutString("AT+UART=115200,0,0\r\n");
    HC05_Print_Response(1000);

    printf("Reading back baud rate...\n");
    BLE_UART_OutString("AT+UART?\r\n");
    HC05_Print_Response(1000);

    printf("Done. Set CONFIGURE_HC05 to 0, flash again, and power cycle the HC-05.\n");
}

int main(void)
{
    // Ensure that interrupts are disabled during initialization
    DisableInterrupts();

    // Initialize the 48 MHz Clock
    Clock_Init48MHz();

    // Initialize the RGB LED on the MSP432 microcontroller
    LED2_Init();

    // Initialize the EUSCI_A0_UART module (printf over USB)
    EUSCI_A0_UART_Init_Printf();

#if CONFIGURE_HC05
    EnableInterrupts();
    HC05_Configure();
    while (1);
#endif

    // Initialize the HC-05 Bluetooth module on EUSCI_A3
    BLE_UART_Init(HC05_BAUD_RATE);

    // Initialize the LD19 lidar on EUSCI_A2 (P3.2)
    LD19_Init();

    // Initialize the DC motors
    Motor_Init();

    // Initialize the bump switches and register the collision handler
    Bumper_Switches_Init(&Bumper_Switches_Handler);

    // Buffer for command strings from the HC-05
    char BLE_UART_Buffer[BLE_UART_BUFFER_SIZE] = {0};

    // Counts finished lidar scans
    uint32_t scan_count = 0;

    // Enable the interrupts used by the modules
    EnableInterrupts();

    // Short delay to let the HC-05 power up
    Clock_Delay1ms(1000);

    BLE_UART_OutString("HC-05 UART Active\r\n");
    printf("LD19 test started\n");

    while(1)
    {
        // Handle a collision as soon as it happens
        if (collision_detected == 1)
        {
            Handle_Collision();
        }

        // Decode any lidar bytes the ISR has collected
        if (LD19_Process())
        {
            scan_count++;

            uint16_t front = LD19_Get_Sector_Min(0, 20);
            uint16_t right = LD19_Get_Sector_Min(90, 20);
            uint16_t back  = LD19_Get_Sector_Min(180, 20);
            uint16_t left  = LD19_Get_Sector_Min(270, 20);

            // Stop before hitting something while driving forward
            if (moving_forward && front != 0 && front < LIDAR_STOP_DISTANCE_MM)
            {
                Motor_Stop();
                moving_forward = 0;
                BLE_UART_OutString("Lidar stop: obstacle ahead\r\n");
            }

            // Send the scan to the laptop (10 frames per second)
            Send_Lidar_Frame();

            // Print every 5th scan (2 times per second) so printf doesn't slow the loop
            if (scan_count % 5 == 0)
            {
                printf("F:%5u  L:%5u  R:%5u  B:%5u mm | %u deg/s | crc %lu | ovf %lu\n",
                       front, left, right, back, LD19_Get_Speed(),
                       (unsigned long)LD19_Get_CRC_Errors(),
                       (unsigned long)LD19_Get_Overflows());
            }
        }

        // Only read Bluetooth when a byte has arrived, so the loop never blocks
        if (BLE_UART_Available())
        {
            int string_size = BLE_UART_InString(BLE_UART_Buffer, BLE_UART_BUFFER_SIZE);

            // Skip the empty line left over when the terminal sends CR+LF
            if (string_size == 0)
            {
                continue;
            }

            printf("BLE UART Data: ");

            for (int i = 0; i < string_size; i++)
            {
                printf("%c", BLE_UART_Buffer[i]);
            }

            printf("\n");

            Process_BLE_UART_Data(BLE_UART_Buffer);
        }
    }
}
