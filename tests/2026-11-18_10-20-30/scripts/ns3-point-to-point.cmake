# Limit the vendor module to the unmodified native point-to-point reference.
build_lib(
  LIBNAME point-to-point
  SOURCE_FILES
    helper/point-to-point-helper.cc
    model/point-to-point-channel.cc
    model/point-to-point-net-device.cc
    model/ppp-header.cc
  HEADER_FILES
    helper/point-to-point-helper.h
    model/point-to-point-channel.h
    model/point-to-point-net-device.h
    model/ppp-header.h
  LIBRARIES_TO_LINK ${libnetwork}
)
