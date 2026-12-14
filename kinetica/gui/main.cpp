#include "KineticaApp.h"

#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[]) {
    hm::gui::KineticaApp app;

    if (!app.initialize(1400, 900)) {
        std::cerr << "Failed to initialize Kinetica Studio" << std::endl;
        return EXIT_FAILURE;
    }

    app.run();
    app.shutdown();

    return EXIT_SUCCESS;
}
