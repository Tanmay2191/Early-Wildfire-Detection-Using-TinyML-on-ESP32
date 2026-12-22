#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class DecisionTree {
                public:
                    /**
                    * Predict class for features vector
                    */
                    int predict(float *x) {
                        if (x[126] <= 0.46192580461502075) {
                            if (x[190] <= 0.4827287346124649) {
                                if (x[32] <= 0.4475975036621094) {
                                    if (x[14] <= 0.47848810255527496) {
                                        if (x[62] <= 0.6895199716091156) {
                                            return 0;
                                        }

                                        else {
                                            return 1;
                                        }
                                    }

                                    else {
                                        if (x[5] <= 0.021992580965161324) {
                                            return 0;
                                        }

                                        else {
                                            return 1;
                                        }
                                    }
                                }

                                else {
                                    if (x[162] <= 0.3163433074951172) {
                                        return 0;
                                    }

                                    else {
                                        if (x[47] <= 0.9219605326652527) {
                                            return 1;
                                        }

                                        else {
                                            return 0;
                                        }
                                    }
                                }
                            }

                            else {
                                if (x[180] <= 0.019784172996878624) {
                                    if (x[76] <= 0.7051695585250854) {
                                        return 0;
                                    }

                                    else {
                                        return 1;
                                    }
                                }

                                else {
                                    if (x[95] <= 0.7171060740947723) {
                                        return 0;
                                    }

                                    else {
                                        if (x[122] <= 0.48096975684165955) {
                                            return 1;
                                        }

                                        else {
                                            return 0;
                                        }
                                    }
                                }
                            }
                        }

                        else {
                            if (x[117] <= 0.009273979812860489) {
                                if (x[12] <= 0.26819266378879547) {
                                    if (x[180] <= 0.015467625577002764) {
                                        return 0;
                                    }

                                    else {
                                        if (x[183] <= 0.8143039345741272) {
                                            return 0;
                                        }

                                        else {
                                            return 1;
                                        }
                                    }
                                }

                                else {
                                    if (x[178] <= 0.4161262512207031) {
                                        return 0;
                                    }

                                    else {
                                        if (x[147] <= 0.22347736358642578) {
                                            return 0;
                                        }

                                        else {
                                            return 1;
                                        }
                                    }
                                }
                            }

                            else {
                                if (x[117] <= 0.014043455012142658) {
                                    if (x[94] <= 0.49350760877132416) {
                                        return 0;
                                    }

                                    else {
                                        if (x[1] <= 0.8513706028461456) {
                                            return 1;
                                        }

                                        else {
                                            return 0;
                                        }
                                    }
                                }

                                else {
                                    if (x[130] <= 0.2220001220703125) {
                                        return 0;
                                    }

                                    else {
                                        if (x[28] <= 0.1781756654381752) {
                                            return 0;
                                        }

                                        else {
                                            return 1;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    /**
                    * Predict readable class name
                    */
                    const char* predictLabel(float *x) {
                        return idxToLabel(predict(x));
                    }

                    /**
                    * Convert class idx to readable name
                    */
                    const char* idxToLabel(uint8_t classIdx) {
                        switch (classIdx) {
                            case 0:
                            return "Safe";
                            case 1:
                            return "Fire";
                            default:
                            return "Houston we have a problem";
                        }
                    }

                protected:
                };
            }
        }
    }