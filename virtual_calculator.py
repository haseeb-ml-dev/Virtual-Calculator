import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

import cv2
import re
import numpy as np
from cvzone.HandTrackingModule import HandDetector

class Button:
    def __init__(self, pos, width, height, value):
        self.pos = pos
        self.width = width
        self.height = height
        self.value = value

    def draw(self, img, hover=False, pressed=False):

        base_color = (50, 50, 50)
        text_color = (255, 255, 255)

        if self.value in ['+', '-', '*', '/', '%']:
            base_color = (0, 150, 255) 
        elif self.value in ['=', 'C', 'BS']:
            base_color = (0, 200, 100)  
        else:
            base_color = (70, 70, 70) 

        if hover:
            base_color = tuple(min(c + 80, 255) for c in base_color)
        if pressed:
            base_color = (30, 30, 30)

        x, y = self.pos
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + self.width, y + self.height), base_color, cv2.FILLED)
        cv2.rectangle(overlay, (x, y), (x + self.width, y + self.height), (200, 200, 200), 2)
        alpha = 0.9
        img[:] = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

        text_size = cv2.getTextSize(self.value, cv2.FONT_HERSHEY_DUPLEX, 2, 2)[0]
        text_x = x + (self.width - text_size[0]) // 2
        text_y = y + (self.height + text_size[1]) // 2
        cv2.putText(img, self.value, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 2, text_color, 2)

    def checkClick(self, x, y):
        return self.pos[0] < x < self.pos[0] + self.width and self.pos[1] < y < self.pos[1] + self.height


def safeEval(expr):
    if not re.fullmatch(r"[0-9\.\+\-\*/%\(\) ]+", expr):
        return "Error"
    try:
        expr = re.sub(r'(\d+(\.\d+)?)%(\d+(\.\d+)?)', r'(\1/100*\3)', expr)
        expr = re.sub(r'(\d+(\.\d+)?)%(?!\d)', r'(\1/100)', expr)
        result = str(eval(expr))
        if result.endswith(".0"):
            result = result[:-2]
        return result
    except ZeroDivisionError:
        return "Divide by 0"
    except:
        return "Error"


cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = HandDetector(detectionCon=0.8, maxHands=1)

# Buttons layout
buttonListValues = [
    ['*', '-', '+', '%'],
    ['7', '8', '9', 'BS'],
    ['4', '5', '6', 'C'],
    ['1', '2', '3', '='],
    ['0', '/', '.']
]

buttonList = []
for y in range(len(buttonListValues)):
    for x in range(len(buttonListValues[y])):
        xpos = x * 110 + 800
        ypos = y * 110 + 150
        buttonList.append(Button((xpos, ypos), 100, 100, buttonListValues[y][x]))

myEquation = ''
delayCounter = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)  

    hands, img = detector.findHands(img, flipType=False)

    cv2.rectangle(img, (780, 40), (1220, 120), (20, 20, 20), cv2.FILLED)
    cv2.rectangle(img, (780, 40), (1220, 120), (0, 255, 180), 2)
    cv2.putText(img, myEquation[-20:], (800, 100), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 255, 180), 2)


    for button in buttonList:
        button.draw(img)

    # Hand Interaction for clicks
    if hands:
        lmList = hands[0]['lmList']
        thumb_tip = lmList[4][:2]
        index_tip = lmList[8][:2]

        x, y = index_tip
        length, info, img = detector.findDistance(thumb_tip, index_tip, img, color=(255, 0, 255), scale=4)

        # Detect button hover
        hovered_button = None
        for button in buttonList:
            if button.checkClick(x, y):
                hovered_button = button
                button.draw(img, hover=True)

        # Detect click
        if length < 50 and delayCounter == 0 and hovered_button:
            hovered_button.draw(img, pressed=True)
            val = hovered_button.value
            if val == '=':
                myEquation = safeEval(myEquation)
            elif val == 'C':
                myEquation = ''
            elif val == 'BS':
                myEquation = myEquation[:-1]
            else:
                myEquation += val
            delayCounter = 1

    if delayCounter != 0:
        delayCounter += 1
        if delayCounter > 10:
            delayCounter = 0

    cv2.imshow("Virtual Calculator", img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
