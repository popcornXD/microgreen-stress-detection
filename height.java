import java.awt.Color;
import java.io.FileWriter;
import java.io.IOException;

//give the height of plant as a percentage of the frame size


public class height
{
        public static double getHeight(Picture input)
{
    int columns = input.width();
    int rows = input.height();
    int totalHeight = 0;
    int validColumns = 0;

    for(int i = 0; i < columns; i++)
    {
        int columnHeight = 0;
        for(int j = 0; j < rows; j++) // top -> bottom
        {
            Color pixel = input.get(i, j);
            ColorHSB pixelHSB = new ColorHSB(pixel);

            // make sure HSB is scaled properly inside isInRange
            if(pixelHSB.isInRange(90, 150, 10, 100, 20, 100))
            {
                columnHeight = rows - j; // height from bottom
                break;
            }
        }

        if(columnHeight > 0) {
            totalHeight += columnHeight;
            validColumns++;
        }
    }

    if(validColumns == 0) return 0;

    double result = (double) totalHeight / validColumns;
    result = (result * 100) / rows; // percentage of image height
    return result;
}



        public static void main(String[] args) throws IOException
        {
            Picture input = new Picture("test.png");
            double height = getHeight(input);
            System.out.println("height: " + height+"%");

        }
}