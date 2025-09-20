import cv2
import numpy

waldoimg = cv2.imread("L.10/waldo.jpg")
waldoperson = cv2.imread("L.10/waldo1123.png")

comparison = cv2.TM_CCOEFF
matching = cv2.matchTemplate(waldoimg,waldoperson,comparison)
min,max,minco,maxco = cv2.minMaxLoc(matching)

#cv2.circle(waldoimg,(164,145),7,(0,255,0),thickness=-1)
height,width,chan = waldoperson.shape
x1,y1=maxco
x2 = x1 + width
y2 = y1 + height
verticals = slice(y1,y2)
horizontals = slice(x1,x2)
waldoarea = waldoimg[verticals,horizontals]
mask = numpy.zeros(waldoimg.shape,dtype="uint8")
final = cv2.addWeighted(waldoimg,0.25,mask,0.75,0)
final[verticals,horizontals] = waldoarea


cv2.imshow("Screen",final)
cv2.waitKey(0)