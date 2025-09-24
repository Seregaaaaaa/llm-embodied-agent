(define (problem task_bathroom)
  (:domain virtualhome)
  (:objects
    character - character
    computer - computer
    keyboard - keyboard
    bathroom - bathroom
  )
  (:init
    (handempty character)
    (at character bathroom)
    (at computer bathroom)
    (at keyboard bathroom)
    (is_off computer)
    (is_off keyboard)
  )
  (:goal (and
    (is_on computer)
  )))